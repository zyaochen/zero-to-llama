# LCPP-24 Embedding、Rerank 与本地 Tool Calling：单机检索池与 MCP 接入

[![在 Colab 中打开](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zyaochen/zero-to-llama/blob/main/colab/24-embedding-rerank-mcp.ipynb)　CPU 模拟器与回归测试可以直接在 Colab 里跑。

对应文档：[book/24-embedding-rerank-mcp.md](../book/24-embedding-rerank-mcp.md)（LCPP-24｜专题｜Embedding、Rerank 与本地 Tool Calling：单机检索池与 MCP 接入）。

验证基线：llama.cpp `master` `5303dd9`（`v1.1.1` / `b13171`）。全部脚本仅依赖 Python 标准库，无 GPU 与模型文件即可在 CPU 上复现单机三模型共存账本、`ubatch` 批处理吞吐扫描、MCP 工具 Schema 预算与端到端 RAG + MCP 延迟拆解。

| 文件 | 运行环境 | 内容 |
|---|---|---|
| `sim_local_mcp.py` | CPU | 离线模拟器：支持 `--scenario all\|mem\|batch\|mcp\|e2e`，分别推算 16/24/32 GB 三模型内存分账与槽位上限、`-ub` 吞吐与插队延迟、多工具 Schema Token 与 GBNF 代价，以及「检索 20 篇 -> 精排 Top-5 -> 3 轮 MCP 调用」端到端耗时与主瓶颈 |
| `test_local_mcp.py` | CPU | 18 个物理约束回归用例，验证双向编码器零 KV、因果编码器单批临时 KV、无 Flash Attention 时计算缓冲二次膨胀、16/24/32 GB 槽位上限、`-ub` 截断检测、前缀缓存失配导致的瓶颈转移与 CPU 抢核退化 |

## 运行

```bash
cd zero-to-llama/24-embedding-rerank-mcp
python3 test_local_mcp.py
python3 sim_local_mcp.py --scenario all
python3 sim_local_mcp.py --scenario mem
python3 sim_local_mcp.py --scenario batch
python3 sim_local_mcp.py --scenario mcp
python3 sim_local_mcp.py --scenario e2e
```
