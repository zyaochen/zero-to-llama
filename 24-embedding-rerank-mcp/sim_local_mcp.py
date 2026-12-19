#!/usr/bin/env python3
"""Offline CPU simulator for LCPP-24: Embedding, Rerank & Local MCP Tool Calling.

Models single-machine 3-model co-location memory budgets, ubatch throughput and
head-of-line queuing for --embedding / --reranking, MCP JSON Schema token and
GBNF grammar overhead, and end-to-end RAG + 3-turn MCP latency breakdowns.

Pure Python standard library (Python 3.9+). Run:
    python3 sim_local_mcp.py --scenario all
    python3 sim_local_mcp.py --scenario mem
    python3 sim_local_mcp.py --scenario batch
    python3 sim_local_mcp.py --scenario mcp
    python3 sim_local_mcp.py --scenario e2e
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

MIB = 1024.0 * 1024.0
GIB = 1024.0 * 1024.0 * 1024.0

KV_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "q8_0": 34.0 / 32.0,  # 1.0625 B/elem (32-elem block + F16 scale)
    "q4_0": 18.0 / 32.0,  # 0.5625 B/elem (32-elem block + F16 scale)
}

BACKEND_CTX_GIB: dict[str, float] = {
    "cuda": 0.35,
    "metal": 0.15,
    "cpu": 0.08,
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    role: str  # "embedding" | "rerank" | "chat"
    params_b: float
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    n_embd: int
    n_ff: int
    max_ctx: int
    pooling: str  # "cls" | "last" | "rank" | "none"
    causal: bool
    weights_gib: dict[str, float]


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    mem_gib: float
    usable_gib: float
    backend: str  # "cuda" | "metal" | "cpu"
    eff_bw_gbs: float
    eff_tflops: float
    launch_ms: float
    reload_gb_s: float = 3.2  # NVMe / OS page-cache reload speed


MODELS: dict[str, ModelSpec] = {
    "bge-m3": ModelSpec(
        name="bge-m3",
        role="embedding",
        params_b=0.568,
        n_layers=24,
        n_heads=16,
        n_kv_heads=0,
        head_dim=64,
        n_embd=1024,
        n_ff=4096,
        max_ctx=8192,
        pooling="cls",
        causal=False,
        weights_gib={"F16": 1.08, "Q8_0": 0.60, "Q4_K_M": 0.41},
    ),
    "Qwen3-Embedding-0.6B": ModelSpec(
        name="Qwen3-Embedding-0.6B",
        role="embedding",
        params_b=0.600,
        n_layers=28,
        n_heads=16,
        n_kv_heads=8,
        head_dim=128,
        n_embd=1024,
        n_ff=3072,
        max_ctx=32768,
        pooling="last",
        causal=True,
        weights_gib={"F16": 1.12, "Q8_0": 0.61, "Q4_K_M": 0.43},
    ),
    "bge-reranker-v2-m3": ModelSpec(
        name="bge-reranker-v2-m3",
        role="rerank",
        params_b=0.568,
        n_layers=24,
        n_heads=16,
        n_kv_heads=0,
        head_dim=64,
        n_embd=1024,
        n_ff=4096,
        max_ctx=8192,
        pooling="rank",
        causal=False,
        weights_gib={"F16": 1.08, "Q8_0": 0.60, "Q4_K_M": 0.41},
    ),
    "Qwen3-Reranker-0.6B": ModelSpec(
        name="Qwen3-Reranker-0.6B",
        role="rerank",
        params_b=0.600,
        n_layers=28,
        n_heads=16,
        n_kv_heads=8,
        head_dim=128,
        n_embd=1024,
        n_ff=3072,
        max_ctx=32768,
        pooling="rank",
        causal=True,
        weights_gib={"F16": 1.12, "Q8_0": 0.61, "Q4_K_M": 0.43},
    ),
    "Qwen3-8B": ModelSpec(
        name="Qwen3-8B",
        role="chat",
        params_b=8.19,
        n_layers=36,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        n_embd=4096,
        n_ff=12288,
        max_ctx=40960,
        pooling="none",
        causal=True,
        weights_gib={"Q4_K_M": 4.68, "Q6_K": 6.24, "Q8_0": 8.11},
    ),
    "Qwen3-14B": ModelSpec(
        name="Qwen3-14B",
        role="chat",
        params_b=14.77,
        n_layers=40,
        n_heads=40,
        n_kv_heads=8,
        head_dim=128,
        n_embd=5120,
        n_ff=17408,
        max_ctx=40960,
        pooling="none",
        causal=True,
        weights_gib={"Q4_K_M": 8.39, "Q6_K": 11.27, "Q8_0": 14.62},
    ),
    "Qwen3-32B": ModelSpec(
        name="Qwen3-32B",
        role="chat",
        params_b=32.76,
        n_layers=64,
        n_heads=64,
        n_kv_heads=8,
        head_dim=128,
        n_embd=5120,
        n_ff=25600,
        max_ctx=40960,
        pooling="none",
        causal=True,
        weights_gib={"Q4_K_M": 18.42, "Q6_K": 24.68},
    ),
}

HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "16g_laptop": HardwareProfile(
        name="16 GB 统一内存/中端卡",
        mem_gib=16.0,
        usable_gib=14.5,
        backend="metal",
        eff_bw_gbs=180.0,
        eff_tflops=12.0,
        launch_ms=1.6,
        reload_gb_s=3.5,
    ),
    "24g_gpu": HardwareProfile(
        name="24 GB 单卡 (RTX 4090/3090 级)",
        mem_gib=24.0,
        usable_gib=22.5,
        backend="cuda",
        eff_bw_gbs=750.0,
        eff_tflops=80.0,
        launch_ms=1.0,
        reload_gb_s=3.2,
    ),
    "32g_gpu": HardwareProfile(
        name="32 GB 单卡 (RTX 5090 级)",
        mem_gib=32.0,
        usable_gib=30.5,
        backend="cuda",
        eff_bw_gbs=1350.0,
        eff_tflops=120.0,
        launch_ms=0.9,
        reload_gb_s=4.0,
    ),
    "16g_cpu": HardwareProfile(
        name="16 GB 纯 CPU (8 核 DDR5)",
        mem_gib=16.0,
        usable_gib=13.5,
        backend="cpu",
        eff_bw_gbs=45.0,
        eff_tflops=1.2,
        launch_ms=2.5,
        reload_gb_s=2.8,
    ),
}


def kv_bytes_per_token(model: ModelSpec, kv_type: str = "q8_0") -> float:
    """Return KV cache bytes per token.

    Non-causal encoders (bge-m3, bge-reranker-v2-m3) allocate 0 KV bytes.
    Causal models allocate 2 * n_layers * n_kv_heads * head_dim * elem_bytes.
    """
    if kv_type not in KV_BYTES_PER_ELEM:
        raise ValueError(f"unsupported kv_type: {kv_type}")
    if not model.causal or model.n_kv_heads == 0:
        return 0.0
    elem_b = KV_BYTES_PER_ELEM[kv_type]
    return float(model.n_layers * 2 * model.n_kv_heads * model.head_dim) * elem_b


def compute_buffer_mib(
    model: ModelSpec,
    ubatch: int,
    *,
    flash_attn: bool = True,
) -> float:
    """Estimate ggml compute scratchpad in MiB as a function of ubatch and Flash Attention."""
    if ubatch <= 0:
        raise ValueError("ubatch must be positive")
    base_mib = 32.0 if model.role in ("embedding", "rerank") else 96.0
    # F32 activations: QKV + residual + FFN gate/up/down scratch
    act_mib = (ubatch * (4 * model.n_embd + 3 * model.n_ff) * 4.0) / MIB
    if flash_attn:
        # Tiled attention scratch scales linearly with ubatch
        attn_mib = (model.n_heads * ubatch * 64 * 4.0) / MIB
    else:
        # Materialized attention score matrix scales quadratically O(u^2)
        attn_mib = (model.n_heads * ubatch * ubatch * 4.0) / MIB
    return base_mib + act_mib + attn_mib


def retrieval_worker_gib(
    model: ModelSpec,
    quant: str,
    ubatch: int = 2048,
    *,
    flash_attn: bool = True,
    kv_type: str = "f16",
) -> dict[str, float]:
    """Memory footprint of a single embedding or reranker llama-server worker."""
    if model.role not in ("embedding", "rerank"):
        raise ValueError(f"{model.name} is not an embedding/rerank model")
    w_gib = model.weights_gib[quant]
    comp_gib = compute_buffer_mib(model, ubatch, flash_attn=flash_attn) / 1024.0
    # Causal encoders still keep a single-batch KV buffer bounded by ubatch (cleared each call)
    scratch_kv_gib = (
        (kv_bytes_per_token(model, kv_type) * ubatch) / GIB if model.causal else 0.0
    )
    return {
        "weights_gib": w_gib,
        "compute_gib": comp_gib,
        "scratch_kv_gib": scratch_kv_gib,
        "total_gib": w_gib + comp_gib + scratch_kv_gib,
    }


def runtime_overhead_gib(topology: str, backend: str) -> float:
    """Per-process backend context overhead across deployment topologies.

    Consistent with LCPP-16: llama-server Router spawns one child llama-server
    process per loaded model, so resident memory matches the number of loaded
    workers plus ~0.04 GiB for the router master.
    """
    if backend not in BACKEND_CTX_GIB:
        raise ValueError(f"unsupported backend: {backend}")
    per_proc = BACKEND_CTX_GIB[backend]
    if topology == "3proc":
        return 3.0 * per_proc
    if topology == "router_all_resident":
        return 3.0 * per_proc + 0.04
    if topology == "router_lru_2":
        return 2.0 * per_proc + 0.04
    raise ValueError(f"unsupported topology: {topology}")


def plan_colocation(
    *,
    label: str,
    usable_gib: float,
    backend: str,
    topology: str,
    emb_model: str,
    emb_quant: str,
    rerank_model: str,
    rerank_quant: str,
    chat_model: str,
    chat_quant: str,
    chat_kv_type: str = "q8_0",
    ctx_per_slot: int = 16384,
    retrieval_ubatch: int = 2048,
    chat_ubatch: int = 512,
    flash_attn: bool = True,
) -> dict[str, object]:
    """Compute single-machine 3-model memory ledger and maximum chat slot capacity."""
    m_emb = MODELS[emb_model]
    m_rr = MODELS[rerank_model]
    m_chat = MODELS[chat_model]

    emb = retrieval_worker_gib(m_emb, emb_quant, retrieval_ubatch, flash_attn=flash_attn)
    rr = retrieval_worker_gib(m_rr, rerank_quant, retrieval_ubatch, flash_attn=flash_attn)
    chat_w = m_chat.weights_gib[chat_quant]
    chat_comp = compute_buffer_mib(m_chat, chat_ubatch, flash_attn=flash_attn) / 1024.0
    rt_gib = runtime_overhead_gib(topology, backend)

    if topology == "router_lru_2":
        # Only chat + the larger of emb/rerank is resident simultaneously
        retrieval_resident = max(emb["total_gib"], rr["total_gib"])
    else:
        retrieval_resident = emb["total_gib"] + rr["total_gib"]

    fixed_gib = retrieval_resident + chat_w + chat_comp + rt_gib
    rem_gib = usable_gib - fixed_gib
    kv_bpt = kv_bytes_per_token(m_chat, chat_kv_type)
    kv_per_slot_gib = (kv_bpt * ctx_per_slot) / GIB

    if rem_gib <= 0.0:
        max_slots = 0
        max_single_ctx = 0
    else:
        max_slots = int(rem_gib // kv_per_slot_gib) if kv_per_slot_gib > 0 else 0
        raw_ctx = int((rem_gib * GIB) // kv_bpt)
        max_single_ctx = min(m_chat.max_ctx, (raw_ctx // 1024) * 1024)

    return {
        "label": label,
        "usable_gib": usable_gib,
        "topology": topology,
        "emb_gib": emb["total_gib"],
        "rerank_gib": rr["total_gib"],
        "chat_fixed_gib": chat_w + chat_comp,
        "runtime_gib": rt_gib,
        "fixed_gib": fixed_gib,
        "remaining_kv_gib": rem_gib,
        "kv_per_slot_gib": kv_per_slot_gib,
        "ctx_per_slot": ctx_per_slot,
        "max_chat_slots": max_slots,
        "max_single_ctx": max_single_ctx,
        "fits_one_slot": max_slots >= 1,
    }


def forward_pass_ms(
    model: ModelSpec,
    quant: str,
    batch_tokens: int,
    seq_len_avg: int,
    hw: HardwareProfile,
    *,
    contention_factor: float = 1.0,
) -> float:
    """Roofline forward pass latency for a single ubatch of embedding/rerank tokens."""
    if batch_tokens <= 0 or seq_len_avg <= 0:
        raise ValueError("batch_tokens and seq_len_avg must be positive")
    w_bytes = model.weights_gib[quant] * GIB
    eff_bw = (hw.eff_bw_gbs / contention_factor) * 1e9
    eff_flops = (hw.eff_tflops / contention_factor) * 1e12

    t_mem_s = w_bytes / eff_bw
    n_seqs = max(1.0, batch_tokens / float(seq_len_avg))
    # Linear projections: 2 * P * tokens; attention QK^T & AV: 4 * L * d_model * seq^2 * n_seqs
    proj_flops = 2.0 * (model.params_b * 1e9) * batch_tokens
    attn_flops = 4.0 * model.n_layers * model.n_embd * (seq_len_avg**2) * n_seqs
    t_comp_s = (proj_flops + attn_flops) / eff_flops
    return max(t_mem_s, t_comp_s) * 1000.0 + hw.launch_ms


def simulate_ubatch_sweep(
    model_name: str,
    quant: str,
    hw: HardwareProfile,
    *,
    num_docs: int = 20,
    tokens_per_doc: int = 448,
    ubatches: tuple[int, ...] = (256, 512, 1024, 2048, 4096),
) -> list[dict[str, object]]:
    """Sweep -ub sizes for batch rerank/embedding throughput, scratch memory, and HoL wait."""
    model = MODELS[model_name]
    rows: list[dict[str, object]] = []

    for ub in ubatches:
        truncated = tokens_per_doc > ub
        eff_doc_tok = min(tokens_per_doc, ub)
        docs_per_pass = max(1, ub // eff_doc_tok)
        n_passes = math.ceil(num_docs / docs_per_pass)

        total_ms = 0.0
        rem_docs = num_docs
        pass_latencies: list[float] = []
        while rem_docs > 0:
            take = min(docs_per_pass, rem_docs)
            toks = take * eff_doc_tok
            lat = forward_pass_ms(model, quant, toks, eff_doc_tok, hw)
            pass_latencies.append(lat)
            total_ms += lat
            rem_docs -= take

        total_toks = num_docs * eff_doc_tok
        tps = total_toks / (total_ms / 1000.0)
        comp_fa_on = compute_buffer_mib(model, ub, flash_attn=True)
        comp_fa_off = compute_buffer_mib(model, ub, flash_attn=False)
        # Head-of-line wait for an interactive single-query request arriving mid-batch
        hol_p99_ms = max(pass_latencies)
        hol_avg_ms = 0.5 * hol_p99_ms

        rows.append(
            {
                "ubatch": ub,
                "truncated": truncated,
                "docs_per_pass": docs_per_pass,
                "n_passes": n_passes,
                "total_ms": total_ms,
                "tok_per_s": tps,
                "comp_fa_on_mib": comp_fa_on,
                "comp_fa_off_mib": comp_fa_off,
                "hol_avg_ms": hol_avg_ms,
                "hol_p99_ms": hol_p99_ms,
            }
        )
    return rows


def estimate_mcp_overhead(
    n_tools: int,
    *,
    avg_params: int = 5,
    verbose_schema: bool = False,
    ctx_size: int = 16384,
    user_prompt_tokens: int = 600,
    prefill_tps: float = 2400.0,
    tool_call_tokens: int = 65,
    total_output_tokens: int = 320,
) -> dict[str, float]:
    """Estimate MCP JSON Schema prompt token cost, TTFT impact, and GBNF overhead."""
    if n_tools < 0:
        raise ValueError("n_tools must be non-negative")
    if n_tools == 0:
        schema_tokens = 0
        gbnf_compile_ms = 0.0
        gbnf_mask_ms = 0.0
        host_sampling_penalty_ms = 0.0
    else:
        base_template = 145
        per_tool = (
            (85 + 34 * avg_params) if verbose_schema else (55 + 22 * avg_params)
        )
        schema_tokens = base_template + n_tools * per_tool
        # GBNF compilation from OpenAI tools JSON Schema (json-schema-to-grammar.cpp)
        gbnf_compile_ms = 0.8 + 0.35 * n_tools
        # Lazy grammar fires only on tool-call tokens (0 ms during free text/thinking)
        gbnf_mask_ms = tool_call_tokens * (0.08 + 0.012 * n_tools)
        # Grammar disables --backend-sampling (LCPP-09), adding host logit copy + sampling
        host_sampling_penalty_ms = total_output_tokens * 0.18

    cold_ttft_ms = (
        ((user_prompt_tokens + schema_tokens) / prefill_tps) * 1000.0 + gbnf_compile_ms
    )
    # With --cache-prompt keeping the static system + tools prefix hot
    cached_ttft_ms = (
        (user_prompt_tokens / prefill_tps) * 1000.0 + 2.0 + gbnf_compile_ms
    )
    ctx_share_pct = (schema_tokens / float(ctx_size)) * 100.0

    return {
        "n_tools": float(n_tools),
        "schema_tokens": float(schema_tokens),
        "ctx_share_pct": ctx_share_pct,
        "cold_ttft_ms": cold_ttft_ms,
        "cached_ttft_ms": cached_ttft_ms,
        "gbnf_compile_ms": gbnf_compile_ms,
        "gbnf_mask_ms": gbnf_mask_ms,
        "host_sampling_penalty_ms": host_sampling_penalty_ms,
    }


def chat_speeds_tps(
    model: ModelSpec,
    quant: str,
    hw: HardwareProfile,
    *,
    contention_factor: float = 1.0,
) -> tuple[float, float]:
    """Return (prefill_tps, decode_tps) from hardware bandwidth and compute ceilings."""
    w_bytes = model.weights_gib[quant] * GIB
    eff_bw = (hw.eff_bw_gbs / contention_factor) * 1e9
    eff_flops = (hw.eff_tflops / contention_factor) * 1e12

    # Decode is strictly bandwidth-bound (reading full dense weights once per token)
    decode_tps = (eff_bw / w_bytes) * 0.82
    # Prefill is compute-bound on GPUs and mixed on CPUs
    prefill_tps = (eff_flops / (2.0 * model.params_b * 1e9)) * 0.65
    return prefill_tps, decode_tps


def simulate_e2e_pipeline(
    *,
    label: str,
    hw: HardwareProfile,
    emb_model: str,
    emb_quant: str,
    rerank_model: str,
    rerank_quant: str,
    chat_model: str,
    chat_quant: str,
    num_candidates: int = 20,
    top_k_docs: int = 5,
    doc_tokens: int = 384,
    query_tokens: int = 64,
    n_mcp_tools: int = 12,
    mcp_turns: int = 3,
    tool_call_tokens: int = 65,
    tool_result_tokens: int = 450,
    final_answer_tokens: int = 280,
    mcp_io_ms_per_turn: float = 38.0,
    prefix_cache: bool = True,
    lru_swaps: int = 0,
    contention_factor: float = 1.0,
    retrieval_ubatch: int = 2048,
) -> dict[str, object]:
    """Simulate full Retrieve 20 -> Rerank Top-5 -> N-Turn MCP Tool Calling pipeline."""
    m_emb = MODELS[emb_model]
    m_rr = MODELS[rerank_model]
    m_chat = MODELS[chat_model]

    # 1. Query embedding (single query)
    emb_ms = forward_pass_ms(
        m_emb,
        emb_quant,
        query_tokens,
        query_tokens,
        hw,
        contention_factor=contention_factor,
    )

    # 2. Local HNSW / ANN lookup (CPU index over ~50k chunks)
    ann_ms = 6.0 * contention_factor

    # 3. Cross-encoder rerank over num_candidates (query + doc pairs)
    pair_tok = query_tokens + doc_tokens
    docs_per_pass = max(1, retrieval_ubatch // pair_tok)
    rerank_ms = 0.0
    rem = num_candidates
    while rem > 0:
        take = min(docs_per_pass, rem)
        rerank_ms += forward_pass_ms(
            m_rr,
            rerank_quant,
            take * pair_tok,
            pair_tok,
            hw,
            contention_factor=contention_factor,
        )
        rem -= take

    # 4. Multi-turn MCP agent loop
    prefill_tps, decode_tps = chat_speeds_tps(
        m_chat, chat_quant, hw, contention_factor=contention_factor
    )
    mcp_meta = estimate_mcp_overhead(
        n_mcp_tools,
        prefill_tps=prefill_tps,
        tool_call_tokens=tool_call_tokens,
        total_output_tokens=mcp_turns * tool_call_tokens + final_answer_tokens,
    )
    schema_tokens = int(mcp_meta["schema_tokens"])
    rag_context_tokens = top_k_docs * doc_tokens
    base_sys_tokens = 220

    prefill_ms = 0.0
    decode_ms = 0.0
    gbnf_ms = 0.0
    mcp_io_ms = 0.0

    # Running prompt length across turns
    turn1_prompt = base_sys_tokens + schema_tokens + rag_context_tokens + query_tokens
    cur_prompt = turn1_prompt

    for turn in range(mcp_turns):
        if turn == 0:
            # Turn 1: system + tools prefix can be cached across requests when prefix_cache=True
            new_toks = (
                rag_context_tokens + query_tokens
                if prefix_cache
                else turn1_prompt
            )
            cache_lookup = 2.0 if prefix_cache else 0.0
        else:
            # Subsequent turns append tool_call + tool_result
            delta = tool_call_tokens + tool_result_tokens
            cur_prompt += delta
            new_toks = delta if prefix_cache else cur_prompt
            cache_lookup = 1.5 if prefix_cache else 0.0

        prefill_ms += (new_toks / prefill_tps) * 1000.0 + cache_lookup
        decode_ms += (tool_call_tokens / decode_tps) * 1000.0
        gbnf_ms += mcp_meta["gbnf_compile_ms"] + mcp_meta["gbnf_mask_ms"]
        mcp_io_ms += mcp_io_ms_per_turn

    # Final grounded answer after last tool result
    final_delta = tool_call_tokens + tool_result_tokens
    cur_prompt += final_delta
    final_new_toks = final_delta if prefix_cache else cur_prompt
    prefill_ms += (final_new_toks / prefill_tps) * 1000.0 + (
        1.5 if prefix_cache else 0.0
    )
    decode_ms += (final_answer_tokens / decode_tps) * 1000.0
    # Host sampling penalty across total generated tokens due to disabled backend sampling
    gbnf_ms += mcp_meta["host_sampling_penalty_ms"]

    # 5. Router LRU swap penalty (if models-max < 3 forces evict + cold reload)
    if lru_swaps > 0:
        # Typical swap reloads chat model or reranker from NVMe / page cache + init
        swap_gib = m_chat.weights_gib[chat_quant] * 0.65 + m_rr.weights_gib[rerank_quant]
        per_swap_ms = (swap_gib / hw.reload_gb_s) * 1000.0 + 350.0
        lru_swap_ms = lru_swaps * per_swap_ms
    else:
        lru_swap_ms = 0.0

    retrieval_ms = emb_ms + ann_ms + rerank_ms
    total_ms = retrieval_ms + prefill_ms + decode_ms + gbnf_ms + mcp_io_ms + lru_swap_ms

    stages = {
        "检索(Emb+ANN+Rerank)": retrieval_ms,
        "LLM Prefill": prefill_ms,
        "LLM Decode": decode_ms,
        "GBNF+采样": gbnf_ms,
        "MCP 工具 IO": mcp_io_ms,
        "Router LRU 换入": lru_swap_ms,
    }
    bottleneck = max(stages, key=lambda k: stages[k])

    return {
        "label": label,
        "emb_ms": emb_ms,
        "ann_ms": ann_ms,
        "rerank_ms": rerank_ms,
        "retrieval_ms": retrieval_ms,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "gbnf_ms": gbnf_ms,
        "mcp_io_ms": mcp_io_ms,
        "lru_swap_ms": lru_swap_ms,
        "total_ms": total_ms,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "bottleneck": bottleneck,
        "bottleneck_pct": (stages[bottleneck] / total_ms) * 100.0,
    }


def run_mem_scenario() -> None:
    print("=== 场景 1：16 / 24 / 32 GB 单机三模型共存内存账本与槽位上限 ===")
    cases = [
        plan_colocation(
            label="16G-Q8检索+8B-Q4 (3proc)",
            usable_gib=14.5,
            backend="metal",
            topology="3proc",
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-8B",
            chat_quant="Q4_K_M",
            chat_kv_type="q8_0",
            ctx_per_slot=16384,
        ),
        plan_colocation(
            label="16G-F16检索+8B-Q4 (3proc)",
            usable_gib=14.5,
            backend="metal",
            topology="3proc",
            emb_model="bge-m3",
            emb_quant="F16",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="F16",
            chat_model="Qwen3-8B",
            chat_quant="Q4_K_M",
            chat_kv_type="q8_0",
            ctx_per_slot=16384,
        ),
        plan_colocation(
            label="16G-Q4检索+8B-Q4 (对照)",
            usable_gib=14.5,
            backend="metal",
            topology="3proc",
            emb_model="bge-m3",
            emb_quant="Q4_K_M",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q4_K_M",
            chat_model="Qwen3-8B",
            chat_quant="Q4_K_M",
            chat_kv_type="q8_0",
            ctx_per_slot=16384,
        ),
        plan_colocation(
            label="24G-Q8检索+14B-Q4 (Router常驻)",
            usable_gib=22.5,
            backend="cuda",
            topology="router_all_resident",
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-14B",
            chat_quant="Q4_K_M",
            chat_kv_type="q8_0",
            ctx_per_slot=32768,
        ),
        plan_colocation(
            label="24G-Qwen3检索+14B-Q4 (因果池)",
            usable_gib=22.5,
            backend="cuda",
            topology="router_all_resident",
            emb_model="Qwen3-Embedding-0.6B",
            emb_quant="Q8_0",
            rerank_model="Qwen3-Reranker-0.6B",
            rerank_quant="Q8_0",
            chat_model="Qwen3-14B",
            chat_quant="Q4_K_M",
            chat_kv_type="q8_0",
            ctx_per_slot=32768,
        ),
        plan_colocation(
            label="24G-Q8检索+32B-Q4 (16k越线)",
            usable_gib=22.5,
            backend="cuda",
            topology="router_all_resident",
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-32B",
            chat_quant="Q4_K_M",
            chat_kv_type="q8_0",
            ctx_per_slot=16384,
        ),
        plan_colocation(
            label="32G-F16检索+32B-Q4 (q8 KV)",
            usable_gib=30.5,
            backend="cuda",
            topology="router_all_resident",
            emb_model="bge-m3",
            emb_quant="F16",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="F16",
            chat_model="Qwen3-32B",
            chat_quant="Q4_K_M",
            chat_kv_type="q8_0",
            ctx_per_slot=16384,
        ),
        plan_colocation(
            label="32G-F16检索+32B-Q4 (f16 KV)",
            usable_gib=30.5,
            backend="cuda",
            topology="router_all_resident",
            emb_model="bge-m3",
            emb_quant="F16",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="F16",
            chat_model="Qwen3-32B",
            chat_quant="Q4_K_M",
            chat_kv_type="f16",
            ctx_per_slot=16384,
        ),
        plan_colocation(
            label="32G-Q8检索+14B-Q6 (高并发)",
            usable_gib=30.5,
            backend="cuda",
            topology="router_all_resident",
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-14B",
            chat_quant="Q6_K",
            chat_kv_type="q8_0",
            ctx_per_slot=32768,
        ),
    ]
    header = (
        f"{'方案':<30} {'可用':>5} {'Emb':>5} {'RR':>5} {'Chat':>6} "
        f"{'RT':>4} {'余量KV':>6} {'槽ctx':>6} {'单槽KV':>6} {'槽数':>4} {'单槽上限':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in cases:
        print(
            f"{r['label']!s:<30} {float(r['usable_gib']):>5.1f} "
            f"{float(r['emb_gib']):>5.2f} {float(r['rerank_gib']):>5.2f} "
            f"{float(r['chat_fixed_gib']):>6.2f} {float(r['runtime_gib']):>4.2f} "
            f"{float(r['remaining_kv_gib']):>6.2f} {int(r['ctx_per_slot']):>6d} "
            f"{float(r['kv_per_slot_gib']):>6.2f} "
            f"{int(r['max_chat_slots']):>4d} {int(r['max_single_ctx']):>8d}"
        )
    print()


def run_batch_scenario() -> None:
    print("=== 场景 2：ubatch (-ub) 对 bge-reranker-v2-m3 (Q8_0) 精排 20 篇×448 tok 的吞吐与排队影响 ===")
    for hw_key in ("24g_gpu", "16g_cpu"):
        hw = HARDWARE_PROFILES[hw_key]
        print(f"-- 硬件：{hw.name} --")
        rows = simulate_ubatch_sweep(
            "bge-reranker-v2-m3", "Q8_0", hw, num_docs=20, tokens_per_doc=448
        )
        header = (
            f"{'-ub':>6} {'截断?':>6} {'篇/批':>5} {'批数':>4} {'总耗时ms':>9} "
            f"{'吞吐tok/s':>10} {'FA开MiB':>8} {'FA关MiB':>8} {'插队P99ms':>10}"
        )
        print(header)
        print("-" * len(header))
        for r in rows:
            trunc = "YES" if r["truncated"] else "no"
            print(
                f"{int(r['ubatch']):>6d} {trunc:>6} {int(r['docs_per_pass']):>5d} "
                f"{int(r['n_passes']):>4d} {float(r['total_ms']):>9.1f} "
                f"{float(r['tok_per_s']):>10.0f} {float(r['comp_fa_on_mib']):>8.1f} "
                f"{float(r['comp_fa_off_mib']):>8.1f} {float(r['hol_p99_ms']):>10.1f}"
            )
        print()


def run_mcp_scenario() -> None:
    print("=== 场景 3：MCP 多工具 JSON Schema 注入的 Token 预算、TTFT 与 GBNF 代价 (16k 上下文, 2400 tok/s prefill) ===")
    header = (
        f"{'工具数':>6} {'Schema风格':<8} {'工具Tok':>8} {'占16k%':>7} "
        f"{'冷TTFTms':>9} {'热TTFTms':>9} {'GBNF编译ms':>10} {'掩码+采样ms':>11}"
    )
    print(header)
    print("-" * len(header))
    for n_tools, verbose in (
        (0, False),
        (1, False),
        (5, False),
        (12, False),
        (20, False),
        (40, False),
        (20, True),
        (40, True),
    ):
        r = estimate_mcp_overhead(n_tools, verbose_schema=verbose)
        style = "verbose" if verbose else "compact"
        gbnf_run = r["gbnf_mask_ms"] + r["host_sampling_penalty_ms"]
        print(
            f"{n_tools:>6d} {style:<8} {int(r['schema_tokens']):>8d} "
            f"{r['ctx_share_pct']:>6.1f}% {r['cold_ttft_ms']:>9.1f} "
            f"{r['cached_ttft_ms']:>9.1f} {r['gbnf_compile_ms']:>10.2f} "
            f"{gbnf_run:>11.1f}"
        )
    print()


def run_e2e_scenario() -> None:
    print("=== 场景 4：端到端「检索 20 篇 -> 精排 Top-5 -> 3 轮 MCP 工具调用 -> 终答」延迟拆解 ===")
    cases = [
        simulate_e2e_pipeline(
            label="24G-GPU 三常驻+缓存开",
            hw=HARDWARE_PROFILES["24g_gpu"],
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-14B",
            chat_quant="Q4_K_M",
            prefix_cache=True,
            lru_swaps=0,
        ),
        simulate_e2e_pipeline(
            label="24G-GPU 三常驻+缓存失配",
            hw=HARDWARE_PROFILES["24g_gpu"],
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-14B",
            chat_quant="Q4_K_M",
            prefix_cache=False,
            lru_swaps=0,
        ),
        simulate_e2e_pipeline(
            label="24G-GPU Router LRU(2换)",
            hw=HARDWARE_PROFILES["24g_gpu"],
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-14B",
            chat_quant="Q4_K_M",
            prefix_cache=True,
            lru_swaps=2,
        ),
        simulate_e2e_pipeline(
            label="16G-统一内存 三常驻+缓存开",
            hw=HARDWARE_PROFILES["16g_laptop"],
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-8B",
            chat_quant="Q4_K_M",
            prefix_cache=True,
            lru_swaps=0,
        ),
        simulate_e2e_pipeline(
            label="16G-CPU 绑核隔离(8B)",
            hw=HARDWARE_PROFILES["16g_cpu"],
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-8B",
            chat_quant="Q4_K_M",
            prefix_cache=True,
            lru_swaps=0,
            contention_factor=1.0,
        ),
        simulate_e2e_pipeline(
            label="16G-CPU 3进程抢核(2.2x)",
            hw=HARDWARE_PROFILES["16g_cpu"],
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-8B",
            chat_quant="Q4_K_M",
            prefix_cache=True,
            lru_swaps=0,
            contention_factor=2.2,
        ),
    ]
    header = (
        f"{'配置':<26} {'检索ms':>7} {'Prefill':>8} {'Decode':>8} "
        f"{'GBNF':>6} {'MCP-IO':>7} {'LRU换入':>8} {'总耗时ms':>9} {'主瓶颈'}"
    )
    print(header)
    print("-" * (len(header) + 14))
    for r in cases:
        bn = f"{r['bottleneck']} ({float(r['bottleneck_pct']):.0f}%)"
        print(
            f"{r['label']!s:<26} {float(r['retrieval_ms']):>7.0f} "
            f"{float(r['prefill_ms']):>8.0f} {float(r['decode_ms']):>8.0f} "
            f"{float(r['gbnf_ms']):>6.0f} {float(r['mcp_io_ms']):>7.0f} "
            f"{float(r['lru_swap_ms']):>8.0f} {float(r['total_ms']):>9.0f} {bn}"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="LCPP-24 offline CPU simulator for Embedding, Rerank & Local MCP."
    )
    parser.add_argument(
        "--scenario",
        choices=("all", "mem", "batch", "mcp", "e2e"),
        default="all",
        help="Scenario to run (default: all)",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "mem"):
        run_mem_scenario()
    if args.scenario in ("all", "batch"):
        run_batch_scenario()
    if args.scenario in ("all", "mcp"):
        run_mcp_scenario()
    if args.scenario in ("all", "e2e"):
        run_e2e_scenario()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
