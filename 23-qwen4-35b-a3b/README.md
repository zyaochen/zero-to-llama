# LCPP-23 Qwen4-35B-A3B：PLE 懒加载、QSA 索引缓存与单卡部署

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-llama/blob/main/colab/23-qwen4-35b-a3b.ipynb)　CPU 账本推算与回归测试可以直接在 Colab 里跑。

对应文档：[book/23-qwen4-35b-a3b.md](../book/23-qwen4-35b-a3b.md)（LCPP-23｜实战｜一张卡跑 Qwen4-35B-A3B：PLE 懒加载、QSA 索引缓存与量化分账）。

验证基线：llama.cpp `master` `5303dd9c7b`（`v1.1.1` / `b13171`，PR #33626 最早包含构建 `b12969`）。全部数字均通过 `../common/hybrid_ledger.py` 和 `../common/dual_models.json` 在 CPU 上推算，不含本机 GPU 实测；上机后须先跑 `llama-fit-params -fitp on` 核对。

| 文件 | 运行环境 | 内容 |
|---|---|---|
| `plan.py` | CPU | 复用 `common/hybrid_ledger.py`，算 QSA 主 KV + `raw|pooled` Indexer（F16 25 KiB/tok、Q8_0 13.28 KiB/tok、Q4_0 7.03 KiB/tok）、GDN F32 状态、PLE 磁盘分片和 24/32/48/96 GB 显存落点 |
| `test_plan.py` | CPU | 10 个回归用例，钉死 QSA Indexer 5 KiB/tok、unsloth/ggml-org 精确字节、24G 越线与 32G/48G/96G 上下文上限 |
| `run_32g.sh` | GPU（`b12969+`） | 32 GB 单卡启动脚本（`--lazy-mode auto` + `-ctk q8_0 -ctv q8_0` + 可选 `--mmproj` 与 `-md mtp`） |
| `run_24g.sh` | GPU（`b12969+`） | 24 GB 单卡启动脚本（`--lazy-mode auto` + `-ot` 后半层 MoE 专家留 CPU + `q4_0` KV） |

## 运行

```bash
cd zero-to-llama/23-qwen4-35b-a3b
python3 test_plan.py
python3 plan.py --matrix
python3 plan.py --card 32 --quant UD-Q4_K_M --kv q8_0 --mtp 3 --mmproj
```
