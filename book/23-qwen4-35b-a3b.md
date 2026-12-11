# LCPP-23｜实战｜一张卡跑 Qwen4-35B-A3B：PLE 懒加载、QSA 索引缓存与量化分账

> **主张（一句话结论）**：在 llama.cpp `master` `5303dd9`（发行版 `v1.1.1` / 滚动构建 `b13171`，PR #33626 最早包含构建 `b12969`）下，单卡部署 Qwen4-35B-A3B 的关键在于用默认的 `--lazy-mode auto` 把 10.73–20.27 GiB 的 PLE n-gram 分片留在磁盘 mmap 不占显存，同时把 llama.cpp 独有的 `raw|pooled` 并排 QSA Indexer 缓存（F16 下 5 KiB/tok、合计 25 KiB/tok）用 `-ctk/-ctv q8_0` 或 `q4_0` 压进显存预算；截至 2026-12-11，32 GB 单卡可全上卡并开到 462,592 token，而 24 GB 单卡固定项 23.10 GiB 越过 23 GiB 预算，必须配 `-ot` 把部分 MoE 路由专家留给 CPU。
>
> **阅读地图**：第 1 章先亮出截至 2026-12-11 主干已合入（`qwen4exp`、`--lazy-mode auto`、`graph_mtp`、`mmproj`）与仍 Open 的三项 PR（FP8 KV #33912、主机稀疏 KV #33774、DFlash2 #33695）边界；第 2 章按源码拆出 `raw|pooled` 256 维 QSA Indexer 的 5 KiB/tok 账本，并和 vLLM / SGLang 横向对比 1M 上下文体积；第 3 章对照 `unsloth` 2-shard 与 `ggml-org` 3-shard 的实测文件字节，算清 `--lazy-mode auto` 的显存与磁盘分账；第 4 章用 `common/hybrid_ledger.py` 和 `23-qwen4-35b-a3b/plan.py` 推算 24 / 32 / 48 / 96 GB 四档落点与启动命令；第 5 章给出上机核对清单与 CPU 回归练习。
>
> **配套代码**：[23-qwen4-35b-a3b](../23-qwen4-35b-a3b)（含 `plan.py`、`test_plan.py`、`run_32g.sh`、`run_24g.sh`） · [共享账本](../common/hybrid_ledger.py) · [Colab Notebook](../colab/23-qwen4-35b-a3b.ipynb)

---

# 第 1 章 · 主干支持与截至 2026-12-11 的边界

Qwen4-35B-A3B（`Qwen/Qwen4-35B-A3B` 提交 `c93e56b887`，2026-12-03 发布）是 40 层混合架构：30 层 Gated DeltaNet（GDN）+ 10 层 QSA 稀疏全注意力，每层 256 个路由专家激活 top-8 加 1 个共享专家（约 3B 激活参数），原生上下文 1,048,576 token，另在第 2 层注入 20.48B PLE n-gram 嵌入表，并带 1 层全注意力 MTP 投机头与 27 层视觉编码器 [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)。

llama.cpp 通过 PR #33626（2026-12-03 合入，merge 提交 `74e7f44650`）引入架构名 `qwen4exp`（`src/models/qwen4exp.cpp`、`conversion/qwen4exp.py`、`src/llama-memory-hybrid-idx.cpp`），最早包含该支持的构建为 **`b12969`**，稳定发行版从 **`v1.1.1`**（`b12977`）起包含；本文核对到 2026-12-11 的 `master` 提交 `5303dd9`（`b13171`） [[2]](https://github.com/ggml-org/llama.cpp/pull/33626)。

![llama.cpp 跑 Qwen4-35B-A3B 的独有实现与 2026-12-11 边界](assets/23-qwen4-35b-a3b/fig-01.svg)

上机前先分清“主干已合入”和“社区仍在 Open PR 阶段”的两张清单：

- **已合入主干（`b12969+` / `v1.1.1+` 直接可用）**：
  - `qwen4exp` 模型图、GDN + QSA 混合内存池与聊天模板 `models/templates/Qwen4-35B-A3B.jinja` [[3]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/models/qwen4exp.cpp)；
  - `--lazy-mode auto`（`common/arg.cpp` 默认行为）：对大于 4 GiB 的 PLE n-gram 张量通过 mmap 从磁盘按需读行，不常驻 RAM 或显存；
  - 内置 MTP 支持（`conversion/qwen4exp.py` 启用 `supports_mtp_export = True`，`qwen4exp.cpp` 实现 `graph_mtp`），可直接配 `ggml-org` 提供的独立 `mtp-Qwen4-35B-A3B-{BF16,Q8_0,Q4_0}.gguf` sidecar；
  - 视觉多模态（`Qwen3VLVision` + `mmproj`）和标准 `-ctk / -ctv` KV 量化（`q8_0` / `q4_0`）。
- **截至 2026-12-11 仍处于 Open 状态（勿按已合入写进生产脚本）**：
  - 专用 FP8 KV cache（PR #33912）；
  - 零拷贝主机稀疏主 KV 卸载（PR #33774）；
  - DFlash2 块扩散草稿（PR #33695，`RadixArk/Qwen4-35B-A3B-Dflash2`，`unsloth` 仓库虽已上传 `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`，仍须等该 PR 合入主干或自行拉分支编译）。

> **回到主线**：确认构建不低于 `b12969`（稳定版 `v1.1.1`），把 PLE 交给默认 `--lazy-mode auto`、KV 交给 `-ctk/-ctv q8_0` 或 `q4_0`、投机解码走已合入的 `graph_mtp`，不要在生产脚本里押注截至 2026-12-11 尚未合入的 FP8 KV 与 DFlash2。

---

# 第 2 章 · QSA Indexer 为什么多吃 5 KiB/tok：三引擎 KV 账本对照

按 `src/models/qwen4exp.cpp` 与 `src/llama-memory-hybrid-idx.cpp`（第 54–56 行）源码，llama.cpp 的混合缓存除了 10 层 QSA 主 KV 与 30 层 GDN F32 循环状态之外，还为 QSA Indexer 分配了一块独立的索引缓存 [[4]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/llama-memory-hybrid-idx.cpp)：

1. **主 KV（10 层 QSA，2 个 KV 头，头维 256）**：F16 下每 token $2 \times 10 \times 2 \times 256 \times 2 = 20,480\text{ B}$（20 KiB/tok）；`q8_0` 为 10,880 B/tok；`q4_0` 为 5,760 B/tok。
2. **QSA Indexer 缓存（`raw|pooled` 并排存储）**：llama.cpp 设 `indexer_kpool_row = 2`，把每个 cell 的原始 key（128 维）与池化 key（128 维）并排存成 256 维，1 个 MQA KV 头，数据类型跟随主 KV `type_k`。因此每 token 占 $10 \times 1 \times 256 \times \text{elem\_bytes}$：
   - 默认 F16：**5,120 B/tok（5.0 KiB/tok）**，1,048,576 token 占 **5.00 GiB**；
   - `-ctk q8_0`：**2,720 B/tok**；
   - `-ctk q4_0`：**1,440 B/tok**。
3. **GDN 循环状态（30 层，写死 F32）**：与 LCPP-22 相同公式，$d_{\text{inner}} = 32 \times 128 = 4096$，$s = 524,288$，$r = 3 \times (4096 + 2 \times 16 \times 128) = 24,576$，每条序列 $30 \times (524,288 + 24,576) \times 4 = 65,863,680\text{ B}$（**62.8125 MiB/槽**）；开 `mtp=3` 回滚快照后占 $4 \times 62.8125 = 251.25\text{ MiB}$。

把主 KV 与 Indexer 合并，三引擎跑同一条 1M 上下文序列的每 token 总 KV 体积一眼分清：

![同一 1M 上下文，llama.cpp F16 Indexer 并排存储让单流 KV 达 25 GiB](assets/23-qwen4-35b-a3b/fig-02.svg)

| 引擎与配置 | 主 KV / tok | Indexer / tok | 合计 / tok | 1M 单流合计 |
|---|---|---|---|---|
| vLLM（`6f7845a`，NVFP4 主 KV + FP8 Indexer） | 5,760 B | 320 B | 5.938 KiB | 5.94 GiB |
| llama.cpp（`5303dd9`，`-ctk q4_0 -ctv q4_0`） | 5,760 B | 1,440 B | 7.031 KiB | 7.03 GiB |
| llama.cpp（`5303dd9`，`-ctk q8_0 -ctv q8_0`） | 10,880 B | 2,720 B | 13.281 KiB | 13.28 GiB |
| SGLang（`13e05b5`，BF16 主 KV + FP8 Indexer） | 20,480 B | 320 B | 20.313 KiB | 20.31 GiB |
| llama.cpp（`5303dd9`，默认 F16） | 20,480 B | 5,120 B | 25.000 KiB | 25.00 GiB |

这正是为什么在 llama.cpp 里跑 Qwen4 长上下文几乎必加 `-fa on -ctk q8_0 -ctv q8_0`（显存紧时加 `q4_0`）：不量化 KV 时，光是 Indexer 一项就在 1M 上下文吃掉 5.00 GiB，把整张 32 GB 卡的剩余空间直接吞光。

> **回到主线**：llama.cpp 并排存 `raw|pooled` 让 F16 总 KV 涨到 25.00 KiB/tok，比 SGLang 还高 4.69 KiB/tok；必须配合 `-ctk/-ctv q8_0`（13.281 KiB/tok）或 `q4_0`（7.031 KiB/tok）才能在消费级单卡上开出长上下文。

---

# 第 3 章 · GGUF 分片拆账：`unsloth` 2-shard 与 `ggml-org` 3-shard

按 2026-12-11 从 Hugging Face blobs API 实测读取的文件字节，两个主流 GGUF 仓库对 20.48B PLE n-gram 表的打包方式截然不同 [[5]](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)[[6]](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)：

- **`unsloth/Qwen4-35B-A3B-GGUF`（提交 `3260a77d6f`）**：明确拆成 2 个分片——shard 1 只装主干模型（常驻 GPU/RAM），shard 2 单独装 PLE n-gram 表（`--lazy-mode auto` 留在 NVMe SSD 上按需 mmap 读行）。这样上机前就能精确算清常驻权重。
- **`ggml-org/Qwen4-35B-A3B-GGUF`（提交 `a13293c9b6`）**：按 3 个分片打包（总大小含 IQ4_NL PLE 表，运行时 `--lazy-mode auto` 同样不会把 PLE 锁进显存），优点是同仓库直接提供官方转出的 `mtp-Qwen4-35B-A3B-{BF16,Q8_0,Q4_0}.gguf`（3.505 / 1.869 / 1.013 GiB）和 `mmproj-Q8_0`（0.572 GiB）。

![unsloth 拆出 PLE 独立分片后，UD-Q4_K_M 主干仅 22.04 GiB 可装进单卡](assets/23-qwen4-35b-a3b/fig-03.svg)

| 发布者与档位 | 常驻主干（或总文件） | 磁盘 PLE 分片 | 总磁盘占用 | 配套 sidecar |
|---|---|---|---|---|
| `unsloth` `UD-Q4_K_M` | 22.04 GiB（23,664,328,800 B） | 10.73 GiB | 32.77 GiB | `mmproj-BF16` 0.84 GiB |
| `unsloth` `UD-Q4_K_XL` | 23.02 GiB（24,719,106,144 B） | 10.73 GiB | 33.75 GiB | `mmproj-BF16` 0.84 GiB |
| `unsloth` `UD-Q6_K` | 27.18 GiB（29,186,981,984 B） | 20.27 GiB | 47.45 GiB | `mmproj-BF16` 0.84 GiB |
| `unsloth` `Q8_0` | 35.61 GiB（38,232,743,776 B） | 20.27 GiB | 55.87 GiB | `mmproj-BF16` 0.84 GiB |
| `ggml-org` `Q2_K`（3 分片合计） | 25.95 GiB（含 PLE） | 随 `--lazy-mode auto` 懒加载 | 25.95 GiB | `mmproj-Q8_0` 0.57 GiB；`mtp-Q4_0` 1.01 GiB |
| `ggml-org` `Q4_K_M`（3 分片合计） | 30.64 GiB（含 PLE） | 随 `--lazy-mode auto` 懒加载 | 30.64 GiB | `mtp-Q8_0` 1.87 GiB |
| `ggml-org` `Q8_0`（3 分片合计） | 45.64 GiB（含 PLE） | 随 `--lazy-mode auto` 懒加载 | 45.64 GiB | `mtp-BF16` 3.51 GiB |

两条实践注意事项：
1. **不要把 PLE 放机械硬盘或慢速 NFS**：`--lazy-mode auto` 省下 10.73–20.27 GiB 显存与主机 RAM 的前提是 NVMe SSD 随机读足够快，且宿主机留出少量 OS page cache 缓存热词 n-gram。
2. **MoE 禁用稠密整文件带宽公式**：`common/hybrid_ledger.py` 的 `tg_bound()` 对 `ffn="moe"` 直接抛 `ValueError`，因为每 token 只激活 top-8 路由专家（约 3B 参数），拿 22.04 GiB 整文件除以带宽只会算出毫无意义的假下界。

> **回到主线**：挑 `unsloth` 的 2-shard 打包配 `ggml-org` 的 `mtp-Q4_0`/`mtp-Q8_0` sidecar，既能用 `common/hybrid_ledger.py` 在启动前算准常驻字节，又能直接吃上主干已合入的 `graph_mtp` 加速。

---

# 第 4 章 · 24 / 32 / 48 / 96 GB 四档单卡推算与启动脚本

用扩展后的 `common/hybrid_ledger.py` 与 `23-qwen4-35b-a3b/plan.py`（假设 `compute=0.5 GiB`、`CUDA ctx=0.5 GiB`、`fit_margin=1.0 GiB`，全部待上机用 `llama-fit-params -fitp on` 实测回填），四档单卡在 `unsloth` + `--lazy-mode auto` 下的精确落点如下：

![按 24 / 32 / 96 GB 显存分三档：PLE 走磁盘 mmap，专家与 KV 按显存留边](assets/23-qwen4-35b-a3b/fig-04.svg)

| 场景（单槽 `np=1`，推算） | 固定显存 | 预算（卡 − 1 GiB） | PLE 磁盘 | 全上卡 | 最长上下文（256 对齐） |
|---|---|---|---|---|---|
| 24 GB 卡 `UD-Q4_K_M`（`q4_0` KV） | 23.10 GiB | 23.00 GiB | 10.73 GiB | 超出（需 `-ot`） | 0（须卸部分专家到 CPU） |
| 32 GB 卡 `UD-Q4_K_M` 纯文本（`q8_0` KV） | 23.10 GiB | 31.00 GiB | 10.73 GiB | OK | 623,616 token |
| 32 GB 卡 `UD-Q4_K_M` + `mmproj` + `mtp-Q4_0`（`mtp=3`，`q8_0` KV） | 25.14 GiB | 31.00 GiB | 10.73 GiB | OK | 462,592 token |
| 32 GB 卡 `UD-Q4_K_M` + `mmproj` + `mtp-Q4_0`（`mtp=3`，`q4_0` KV） | 25.14 GiB | 31.00 GiB | 10.73 GiB | OK | 873,984 token |
| 48 GB 卡 `UD-Q6_K` + `mmproj` + `mtp-Q8_0`（`mtp=3`，`q8_0` KV） | 31.14 GiB | 47.00 GiB | 20.27 GiB | OK | 1,048,576 token（满 1M） |
| 96 GB 卡（如 RTX PRO 6000）`Q8_0` + `mmproj` + `mtp-Q8_0`（`mtp=3`，`q8_0` KV） | 39.56 GiB | 95.00 GiB | 20.27 GiB | OK | 1,048,576 token（满 1M） |

32 GB 单卡（RTX 5090）启动命令（对应 `23-qwen4-35b-a3b/run_32g.sh`）：

```bash
llama-server \
  -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  -ngl 99 --lazy-mode auto -fa on \
  -ctk q8_0 -ctv q8_0 -c 65536 -np 1 \
  --mmproj mmproj-BF16.gguf \
  -md mtp-Qwen4-35B-A3B-Q4_0.gguf --draft-max 3 \
  --host 0.0.0.0 --port 8080
```

24 GB 单卡（RTX 4090 / 3090）因固定项 23.10 GiB 略超 23.00 GiB 预算，必须把部分后层 MoE 路由专家放到 CPU，再配合 `q4_0` KV 开 32K–64K 单槽上下文（对应 `23-qwen4-35b-a3b/run_24g.sh`）：

```bash
llama-server \
  -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  -ngl 99 --lazy-mode auto \
  -ot "blk\.(2[4-9]|3[0-9])\.ffn_.*_exps\.weight=CPU" \
  -fa on -ctk q4_0 -ctv q4_0 -c 32768 -np 1 \
  --host 0.0.0.0 --port 8080
```

> **回到主线**：32 GB 是 Qwen4-35B-A3B 4-bit 全层上卡加 MTP 与视觉的甜点线（`q8_0` KV 推算 462,592 token）；24 GB 卡在 23.10 GiB 处越过 23 GiB 预算，必须借助 `-ot` 把后半层 MoE 专家留 CPU；48 GB 和 96 GB 卡则能直接顶满 1,048,576 原生上下文。

---

# 第 5 章 · 上机核对清单与 CPU 回归练习

## 5.1 CPU 离线练习

不装 `llama.cpp`、不需要 GPU，直接在仓库内跑完共享账本与本章回归测试：

```bash
cd zero-to-llama
python3 common/test_hybrid_ledger.py
cd 23-qwen4-35b-a3b
python3 test_plan.py
python3 plan.py --matrix
python3 plan.py --card 32 --quant UD-Q4_K_M --kv q8_0 --mtp 3 --mmproj
```

## 5.2 上机前五步核对清单

1. **先查构建号**：`llama-server --version` 必须 `>= b12969`（稳定发行版 `>= v1.1.1`），旧版 `v0.8.0`（`0ec4027`）不认识 `qwen4exp`。
2. **先跑 `llama-fit-params -fitp on`**：用真实驱动与硬件的 CUDA context 和 compute buffer 回填 `plan.py` 中的 0.5 + 0.5 GiB 假设项，再决定最终 `-c` 与 `-ot` 卸载层数。
3. **检查 PLE 懒加载日志**：启动 `-v` 日志中应确认 PLE 张量走 lazy/mmap 路径，而非整张 10.73–20.27 GiB 表被锁进显存或主机 RAM。
4. **确认 `-fa on` 与 `-ctk/-ctv` 生效**：不加 `-fa on` 时量化 V cache 可能被回退，导致 Indexer + 主 KV 回到 25.00 KiB/tok 的 F16 体积。
5. **用 `llama-bench` 与 `perplexity --kl-divergence` 验 KLD**：对 `q8_0` 与 `q4_0` KV 分别测 KLD，确认在自己的长上下文任务上质量没有退化再上线。

> **回到主线**：把 `b12969+` 构建号、`llama-fit-params` 显存回填、PLE 懒加载日志和 `q8_0`/`q4_0` KV 的 KLD 四步全部跑通，这套从离线账本到单卡落地的闭环才真正成立。

---

# 诚实清单（边界与未实测项）

- **全章数字均为启动前推算，无本机 GPU 实测**：本机无 GPU，`common/dual_models.json` 中 `qwen4-35b-a3b` 的 `measurement_status` 保持 `pending_gpu_measurement`；`compute=0.5 GiB`、`CUDA ctx=0.5 GiB`、`fit_margin=1.0 GiB` 为沿用 LCPP-20/22 的假设默认值。
- **不提供 MoE 的 decode 速度推算**：`hybrid_ledger.py` 刻意拒绝为 MoE 计算整文件扫描 `tg_bound`，真实 pp/tg 须上机用 `llama-bench` 测量。
- **`ggml-org` 3 分片常驻拆分未逐张量解析**：`dual_models.json` 中 `ggml-org` 登记的是 3 分片总字节（含 IQ4_NL PLE），运行时 `--lazy-mode auto` 实际常驻显存会低于总字节；想在启动前精确拆主干与 PLE，请以 `unsloth` 2-shard 为准。
- **三项高关注 PR 状态随上游演变**：FP8 KV（#33912）、主机稀疏 KV（#33774）与 DFlash2（#33695）的 Open 状态核对于 2026-12-11，读者阅读时如已合入主干，可按新主干参数实测更新。

# 修订记录

| 日期 | 版本 | 说明 |
|---|---|---|
| 2026-12-11 | v1.0 | 初版发布，锚定 llama.cpp `master` `5303dd9`（`v1.1.1` / `b13171`，`b12969+`）；扩展 `common/hybrid_ledger.py` 与 `common/dual_models.json` 支持 QSA Indexer 与 PLE 懒加载分账，补齐 `23-qwen4-35b-a3b/` |

# 参考文献

[1] Qwen. Qwen4-35B-A3B 模型卡与 config.json (`c93e56b887`). Hugging Face (2026-12-03) <https://huggingface.co/Qwen/Qwen4-35B-A3B>

[2] ggml-org/llama.cpp PR #33626: `model: qwen4` (merged `74e7f44650`, build `b12969`). GitHub <https://github.com/ggml-org/llama.cpp/pull/33626>

[3] ggml-org/llama.cpp `src/models/qwen4exp.cpp` (`5303dd9`). GitHub <https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/models/qwen4exp.cpp>

[4] ggml-org/llama.cpp `src/llama-memory-hybrid-idx.cpp` (`5303dd9`). GitHub <https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/llama-memory-hybrid-idx.cpp>

[5] unsloth. `Qwen4-35B-A3B-GGUF` (`3260a77d6f`). Hugging Face <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>

[6] ggml-org. `Qwen4-35B-A3B-GGUF` (`a13293c9b6`). Hugging Face <https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF>

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-llama/blob/main/colab/23-qwen4-35b-a3b.ipynb) · 上一章：[LCPP-22｜实战｜一张卡跑 Qwen3.8-27B](./22-qwen38-27b.md) · [目录](./README.md)
