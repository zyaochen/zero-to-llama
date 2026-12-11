#!/usr/bin/env python3
"""LCPP-23：Qwen4-35B-A3B 在 llama.cpp 下的显存与磁盘分账规划器（纯标准库，复用 common/hybrid_ledger.py）。

验证基线：llama.cpp master 5303dd9c7b（v1.1.1 / b13171，PR #33626 最早包含构建 b12969）。
所有数字都是启动前的字节推算，不含本机 GPU 实测；上机后须先跑 llama-fit-params -fitp on 核对。

用法：
  python3 plan.py --matrix
  python3 plan.py --card 32 --quant UD-Q4_K_M --kv q8_0 --mtp 3 --mmproj
  python3 plan.py --card 96 --quant Q8_0 --kv q8_0 --mtp 3 --mmproj
  python3 plan.py --card 24 --quant UD-Q4_K_M --kv q4_0
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
import hybrid_ledger as hl  # noqa: E402

MODEL = 'qwen4-35b-a3b'
GiB = hl.GiB
MiB = hl.MiB
KiB = hl.KiB


def mtp_sidecar_for(man, quant):
    """按主模型精度挑 ggml-org 的 MTP sidecar（Q8_0/UD-Q6_K 配 mtp_q8_0，其余配 mtp_q4_0）。"""
    key = 'mtp_q8_0' if ('Q8' in quant or 'Q6' in quant) else 'mtp_q4_0'
    return key, hl.sidecar_bytes(man, MODEL, 'ggml-org', key)


def summarize_scenario(man, label, card, quant, kv='q8_0', n_seq=1, mtp=0, mmproj=False, publisher='unsloth'):
    mtp_key, mtp_b = (mtp_sidecar_for(man, quant) if mtp > 0 else ('none', 0))
    _, fixed, notes = hl.stack(
        man, MODEL, publisher, quant, 0, kv=kv, n_seq=n_seq, mtp=mtp,
        mmproj=mmproj, mtp_sidecar_bytes=mtp_b
    )
    mc = hl.max_ctx(
        man, MODEL, publisher, quant, kv=kv, n_seq=n_seq, mtp=mtp,
        mmproj=mmproj, card_gib=card, mtp_sidecar_bytes=mtp_b
    )
    bud = hl.budget(card)
    ple_disk = notes['ple_lazy_disk_bytes']
    return {
        'label': label,
        'card_gib': card,
        'quant': quant,
        'publisher': publisher,
        'kv': kv,
        'n_seq': n_seq,
        'mtp': mtp,
        'mtp_sidecar': mtp_key,
        'mmproj': mmproj,
        'fixed_gib': fixed / GiB,
        'budget_gib': bud / GiB,
        'ple_disk_gib': ple_disk / GiB,
        'fits_full_gpu': fixed <= bud,
        'max_ctx': mc,
    }


def print_matrix(man):
    g = hl.geometry(man, MODEL)
    print('Qwen4-35B-A3B（llama.cpp 架构 qwen4exp，最早构建 b12969 / 稳定版 v1.1.1+）')
    print('  40 层 = 30 层 GDN（F32 状态 %.3f MiB/槽）+ 10 层 QSA（2 KV 头 x 256）' % (hl.rec_per_seq(g) / MiB))
    print('  主 KV + QSA Indexer（raw|pooled 256 维，跟随 type_k）每 token：')
    for kv in ('f16', 'q8_0', 'q4_0'):
        main_b = hl.kv_per_token(g, kv)
        idx_b = hl.indexer_per_token(g, kv)
        tot_b = hl.kv_total_per_token(g, kv)
        print('    %-4s  主 KV %7.0f B + Indexer %5.0f B = %7.0f B/tok (%.3f KiB/tok, 1M=%.2f GiB)' % (
            kv, main_b, idx_b, tot_b, tot_b / KiB, tot_b * 1_048_576 / GiB))
    print()
    cases = [
        ('24G 全上卡测试 (UD-Q4_K_M, q4_0)', 24, 'UD-Q4_K_M', 'q4_0', 1, 0, False),
        ('32G 纯文本 (UD-Q4_K_M, q8_0)', 32, 'UD-Q4_K_M', 'q8_0', 1, 0, False),
        ('32G +mmproj +MTP3 (UD-Q4_K_M, q8_0)', 32, 'UD-Q4_K_M', 'q8_0', 1, 3, True),
        ('32G +mmproj +MTP3 (UD-Q4_K_M, q4_0)', 32, 'UD-Q4_K_M', 'q4_0', 1, 3, True),
        ('48G +mmproj +MTP3 (UD-Q6_K, q8_0)', 48, 'UD-Q6_K', 'q8_0', 1, 3, True),
        ('96G +mmproj +MTP3 (Q8_0, q8_0)', 96, 'Q8_0', 'q8_0', 1, 3, True),
    ]
    print('%-38s  %8s  %8s  %10s  %10s' % ('场景（unsloth --lazy-mode auto）', '固定GiB', 'PLE盘GiB', '全上卡', '最长上下文'))
    print('-' * 84)
    for label, card, quant, kv, n_seq, mtp, mm in cases:
        r = summarize_scenario(man, label, card, quant, kv, n_seq, mtp, mm)
        fit_s = 'OK' if r['fits_full_gpu'] else '需 -ot'
        ctx_s = '%s' % format(r['max_ctx'], ',') if r['max_ctx'] else '0 (卸专家)'
        print('%-38s  %8.2f  %8.2f  %10s  %10s' % (
            r['label'], r['fixed_gib'], r['ple_disk_gib'], fit_s, ctx_s))


def main(argv=None):
    ap = argparse.ArgumentParser(description='LCPP-23 Qwen4-35B-A3B 显存与磁盘分账规划器')
    ap.add_argument('--matrix', action='store_true', help='打印各卡型对比矩阵')
    ap.add_argument('--card', type=float, default=32.0)
    ap.add_argument('--publisher', choices=['unsloth', 'ggml-org'], default='unsloth')
    ap.add_argument('--quant', default='UD-Q4_K_M')
    ap.add_argument('--kv', choices=sorted(hl.KV_BYTES), default='q8_0')
    ap.add_argument('--ctx', type=int, default=65536)
    ap.add_argument('--np', type=int, default=1)
    ap.add_argument('--mtp', type=int, default=0)
    ap.add_argument('--mmproj', action='store_true')
    args = ap.parse_args(argv)

    man = hl.load_manifest()
    if args.matrix:
        print_matrix(man)
        return 0

    mtp_key, mtp_b = (mtp_sidecar_for(man, args.quant) if args.mtp > 0 else ('none', 0))
    rows, total, notes = hl.stack(
        man, MODEL, args.publisher, args.quant, args.ctx,
        kv=args.kv, n_seq=args.np, mtp=args.mtp, mmproj=args.mmproj,
        mtp_sidecar_bytes=mtp_b
    )
    bud = hl.budget(args.card)
    mc = hl.max_ctx(
        man, MODEL, args.publisher, args.quant,
        kv=args.kv, n_seq=args.np, mtp=args.mtp, mmproj=args.mmproj,
        card_gib=args.card, mtp_sidecar_bytes=mtp_b
    )
    print('Qwen4-35B-A3B | %s %s | %g GiB 卡 | KV=%s | np=%d | mtp=%d (%s) | mmproj=%s' % (
        args.publisher, args.quant, args.card, args.kv, args.np, args.mtp, mtp_key, args.mmproj))
    for name, b in rows:
        print('  %-48s %8.2f GiB' % (name, b / GiB))
    print('  %-48s %8.2f GiB / 预算 %.2f GiB  %s' % (
        '常驻显存合计（推算）', total / GiB, bud / GiB, 'OK' if total <= bud else '超出（需 -ot）'))
    if notes['ple_lazy_disk_bytes']:
        print('  独立 PLE n-gram 分片（--lazy-mode auto 留磁盘）：%.2f GiB' % (
            notes['ple_lazy_disk_bytes'] / GiB))
    print('  单卡全上卡最长上下文（推算）：%s token' % format(mc, ','))
    return 0


if __name__ == '__main__':
    sys.exit(main())
