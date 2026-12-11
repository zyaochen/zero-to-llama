# LCPP-23｜实战｜一张卡跑 Qwen4-35B-A3B：源码管线、PLE 懒加载、并排 QSA 索引与量化分账

> **主张（一句话结论）**：在 llama.cpp `master` `5303dd9`（稳定版 `v1.1.1` / 滚动构建 `b13171`，PR `#33626` 最早包含构建 `b12969`）上单卡跑 Qwen4-35B-A3B，成败全在两把剪刀：第一把用默认的 `--lazy-mode auto`（且绝不加 `--no-mmap`）把 10.73–20.27 GiB 的 PLE n-gram 分片留在 NVMe 磁盘按需 mmap，把常驻显存从 32–55 GiB 压到 22.04 GiB 起步；第二把用 `-fa on -ctk q8_0 -ctv q8_0`（显存紧时 `q4_0`）把 llama.cpp 独有的 `raw|pooled` 256 维并排 QSA Indexer 缓存从 F16 的 25.00 KiB/tok 压到 13.281 或 7.031 KiB/tok。按 `common/hybrid_ledger.py` 离线推算，32 GB 单卡（RTX 5090）可全上卡并开出 462.6K–874.0K 上下文，48 GB 与 96 GB 单卡可直达 1,048,576 token 满窗，而 24 GB 单卡因固定项 23.10 GiB 越过 23.00 GiB 预算，必须用 `-ot` 把后 8–16 层路由专家放到 CPU 并以 `llama-fit-params -fitp on` 上机收口。
>
> **阅读地图**：第 1 章对标 `LCPP-22` 认清 Qwen4-35B-A3B 的 40 层混合几何、版本地板（`b12969` / `v1.1.1`）以及截至 2026-12-11 已合入与仍 Open 的 3 项 PR 边界；第 2 章走读 `conversion/qwen4exp.py`、`src/models/qwen4exp.cpp`、`src/llama-memory-hybrid-idx.cpp` 与 `src/llama-model.cpp`，拆清流式 PLE 转换、4 GiB 懒加载机制、signed square root 扩张短卷积与 `raw|pooled` 并排索引；第 3 章分开算清主 KV、并排 Indexer 与 62.8125 MiB/槽的 F32 GDN 循环状态，并与 vLLM / SGLang 横向比对 1M 上下文体积；第 4 章核对 `unsloth` 2-shard 与 `ggml-org` 3-shard 的实测字节与混搭策略；第 5 章给出 24 / 32 / 48 / 96 GB 四档单卡的 8 行逐项堆叠与 24 GB 卡 `-ot` 精确切层推导（0.455 GiB/层）；第 6 章拆解已合入主干的 `graph_mtp` 四路 HC 草稿图与未合入的 DFlash2 PR `#33695` 现状；第 7 章讲清为什么 MoE 不能套用稠密整文件带宽公式，并按约 3B 激活字节给出四类本地硬件的理论带宽上限；第 8 章展开 `--jinja` 聊天模板、四档 `reasoning_effort`、官方两套采样参数及图像/长视频多模态输入；第 9 章收拢四档启动脚本、`-v` 启动日志 7 行必查清单、7 类高频排障表、诚实清单与参考文献。
>
> **配套代码**：[23-qwen4-35b-a3b](../23-qwen4-35b-a3b)（含 `plan.py`、`test_plan.py`、`run_32g.sh`、`run_24g.sh`） · [共享账本](../common/hybrid_ledger.py) · [Colab Notebook](../colab/23-qwen4-35b-a3b.ipynb)

---

# 第 1 章 · 版本地板、架构名与 2026-12-11 的主干边界

上一章 `LCPP-22` 用一张 24 GB 卡跑通了稠密 27B 的 Qwen3.8-27B。但把同样的本地部署套路直接搬到 **Qwen4-35B-A3B**（`Qwen/Qwen4-35B-A3B`，提交 `c93e56b887`，2026-12-03 发布）上，有三件事完全变了：它是每层 256 路由专家只激活 top-8 的稀疏 MoE、它在第 2 层额外挂了一张 20.48B 参数的静态 n-gram 查表（PLE）、它的 10 层全注意力换成了带 4:1 压缩索引器的 Qwen Sparse Attention（QSA），原生上下文也从 262,144 拉到了 **1,048,576（1M）** [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)。

## 1.1 和 `LCPP-22` 的 Qwen3.8-27B 逐项对照

把 `config.json`（`c93e56b887`）和上一章的主角并排放在一起，后面的内存、显存与磁盘三本账就立刻透明：

| 维度 | Qwen3.8-27B（`LCPP-22`） | Qwen4-35B-A3B（本章） | 对 llama.cpp 单卡部署的影响 |
|---|---|---|---|
| llama.cpp 架构名 | `qwen35` | **`qwen4exp`** | 低于 `b12969` 的旧二进制直接报 `unknown model architecture` |
| 模型类型与参数 | 稠密 27B（全激活） | MoE 35B（~3B 激活）+ **20.48B PLE** + 2B MTP | 权重分成“常驻主干”与“NVMe 磁盘懒加载 PLE”两份 |
| 层数与注意力排布 | 64 层（48 GDN + 16 全注意） | **40 层（30 GDN + 10 QSA，3:1 交替）** | 全注意层少 37.5%，但多出一份 QSA Indexer 独立缓存 |
| 隐藏维与残差流 | `n_embd = 5120`（单流） | `n_embd = 2048`，**4 路 HC（`8192` 维）** | 残差主干、PLE 短卷积与 MTP 隐状态宽度均为 `4 × 2048 = 8192` |
| 全注意力头型 | GQA `24Q / 4KV`，`head_dim = 256` | QSA `16Q / 2KV`，`head_dim = 256` + Indexer `4Q / 1KV × 128` | F16 主 KV 从 64 KiB/tok 降到 20 KiB/tok，另加并排 Indexer 5 KiB/tok |
| QSA 稀疏预算 | 无 | `indexer_top_k = 2048`（512 块 × 4 压缩比） | 超过 2,048 token 后注意力只算选出的 top-512 块 + 3 个尾 token |
| GDN 循环状态 | 48 层，`16K / 48V`，F32 单槽 149.63 MiB | 30 层，`16K / 32V`，F32 单槽 **62.8125 MiB** | 状态池不到上一章的一半，单卡开 MTP 回滚快照压力轻不少 |
| PLE n-gram 表 | 无 | 10,000,000 行 × 2048（仅第 2 层） | GGUF 占 10.73–20.27 GiB，靠 `--lazy-mode auto` 留在 NVMe 磁盘 |
| 投机解码 MTP | 部分 GGUF 内嵌 MTP 层 | 主干已合入 **`graph_mtp`**，配 `ggml-org` 独立 sidecar | `-md mtp-Qwen4-35B-A3B-Q4_0.gguf --draft-max 3` 直接可用 |
| 视觉塔 | 27 层 Qwen3-VL ViT (`mmproj`) | 同构 27 层 Qwen3-VL ViT (`mmproj`) | `unsloth` BF16 0.841 GiB / `ggml-org` Q8_0 0.572 GiB |
| 原生上下文 | 262,144 | **1,048,576（1M）** | 48 GB / 96 GB 单卡配 `q8_0` KV 可跑满 1M |

## 1.2 版本地板与 2026-12-11 的主干边界

llama.cpp 对 Qwen4 的支持由 PR `#33626`（`model: qwen4`，2026-12-03 18:18Z 合入 `master`，merge commit `74e7f44650`）一次性带入，对应三份核心源码：`src/models/qwen4exp.cpp`（1,643 行）、`src/llama-memory-hybrid-idx.cpp`（1,003 行）与 `conversion/qwen4exp.py`（291 行），外加聊天模板 `models/templates/Qwen4-35B-A3B.jinja` [[2]](https://github.com/ggml-org/llama.cpp/pull/33626) [[3]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/models/qwen4exp.cpp)。

- **版本地板（两条，缺一不可）**：滚动构建至少 **`b12969`**（2026-12-03 19:27Z 发布，最早包含 PR `#33626`）；稳定发行版至少 **`v1.1.1`**（`b12977`，2026-12-04 发布）。本章全部源码引用与命令均核对至 2026-12-11 的 `master` 提交 **`5303dd9`**（滚动构建 **`b13171`**） [[7]](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1)。

![llama.cpp 跑 Qwen4-35B-A3B 的独有实现与 2026-12-11 边界](assets/23-qwen4-35b-a3b/fig-01.svg)

上机之前先划一条硬红线，把“主干已合入能直接用”和“截至 2026-12-11 仍 Open 未合入”的功能彻底分开：

| 功能项 | 截至 2026-12-11 状态 | 上游出处与工程含义 |
|---|---|---|
| `qwen4exp` 骨干（GDN + QSA + 4 路 HC + PLE） | **已合入**（`b12969+` / `v1.1.1+`） | PR `#33626`，`src/models/qwen4exp.cpp` 直接运行 [[2]](https://github.com/ggml-org/llama.cpp/pull/33626) |
| `--lazy-mode auto` 磁盘 mmap 懒加载 PLE | **已合入**（默认开启） | `common/arg.cpp`、`src/llama-model.cpp`：> 4 GiB PLE 不常驻显存/RAM |
| 内置 MTP 投机（`graph_mtp` + sidecar） | **已合入** | `conversion/qwen4exp.py` `supports_mtp_export=True`，配 `ggml-org` sidecar |
| 原生多模态视觉（`mmproj`） | **已合入** | 复用 `Qwen3VLVisionModel`，`--mmproj` 直接读图 |
| 标准 `-ctk / -ctv` KV 量化（`q8_0` / `q4_0`） | **已合入**（需配 `-fa on`） | 同时把主 KV 与并排 Indexer 一起量化 |
| 专用 FP8 KV cache | **Open 未合入** | PR `#33912`——生产脚本勿传 FP8 KV 标志 [[8]](https://github.com/ggml-org/llama.cpp/pull/33912) |
| 零拷贝主机稀疏主 KV 卸载 | **Open 未合入** | PR `#33774`——当前主 KV 仍在显存内按 `-c` 静态分配 [[9]](https://github.com/ggml-org/llama.cpp/pull/33774) |
| DFlash2 块扩散草稿支持 | **Open 未合入** | PR `#33695`——即便 `unsloth` 已放 `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`，主干仍不能加载 [[10]](https://github.com/ggml-org/llama.cpp/pull/33695) |

> **回到主线**：确认本地二进制不低于 `b12969`（稳定版 `v1.1.1`），就能直接吃上 `qwen4exp`、默认 `--lazy-mode auto` 磁盘 PLE、`-ctk/-ctv` KV 量化、`mmproj` 看图和 `graph_mtp` 投机，同时避开把三个尚未合入的 Open PR 写进自动化脚本。

---

# 第 2 章 · 源码走读：`qwen4exp.cpp`、`llama-memory-hybrid-idx.cpp` 与 `conversion/qwen4exp.py`

想把 Qwen4-35B-A3B 在单卡上调顺，只背命令行标志不够——你得知道 `--no-mmap` 为什么会突然吃光 20 GiB 内存、为什么 llama.cpp 的 Indexer 缓存比 vLLM/SGLang 胖出 16 倍、为什么 GGUF 里找不到独立的 `nextn_fc_embedding` 张量。把 `conversion/qwen4exp.py`、`src/llama-model.cpp`、`src/models/qwen4exp.cpp` 和 `src/llama-memory-hybrid-idx.cpp` 四段源码连成一条线，这些疑问一次落地。

![llama.cpp qwen4exp 四层管线：流式 PLE、4 GiB 懒加载与并排索引](assets/23-qwen4-35b-a3b/fig-05.svg)

## 2.1 `conversion/qwen4exp.py`：流式写 20.48B PLE 与 4 组同输入权重预合并

Hugging Face 原始 BF16 检查点里，PLE 表被拆成多个 `.ngram_embedding.shard_*` 文件，总大小超过 40 GB（反量化成 F32 超过 80 GB）。如果转换脚本像普通嵌入表那样把全部 shard 一次性 `torch.cat` 进内存，64 GB 内存的工作站直接 OOM。看 `conversion/qwen4exp.py`（L220–276）的解法 [[11]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/conversion/qwen4exp.py)：

1. **`gguf.LazyChunkedTensor` 流式逐片写出（L229–275）**：`_place_ple_shard()` 收集完所有 `split_ngram_parts` 分片句柄后，并不立刻读取数据，而是包装成一个 `LazyChunkedTensor` 对象作为 `per_layer_token_embd.weight` 交给 `gguf_writer`，写出时每次只在内存里常驻**一个 shard**。如果是 FP8 源表且命中 `_fp8_e4m3_preserved`，原样以 `uint8` 字节流写出并附带单元素 F32 张量 `per_layer_token_embd.scale`；其他量化类型则在流式读取时直接把 `weight_scale` 折进去。
2. **4 组共享同一输入的投影在转换期预合并（L220–225）**：`_SHARED_INPUT_MERGES` 把运行时读取同一激活张量的成对线性层直接拼成单个 `[a | b]` 权重，减少推理时的 kernel 发射与激活重复读取：
   - 全 40 层：`HC_ATTN_DOWN` + `HC_ATTN_INJECT` → `HC_ATTN_DOWN_INJECT`；`HC_FFN_DOWN` + `HC_FFN_INJECT` → `HC_FFN_DOWN_INJECT`；
   - 30 层 GDN：`ATTN_QKV` + `ATTN_GATE` → `ATTN_QKV_GATE`；`SSM_BETA` + `SSM_ALPHA` → `SSM_BETA_ALPHA_CAT`。
3. **MTP 投影预拼接与 QSA Indexer QK 拆分（L190–214）**：
   - 把 `nextn_fc_embedding.weight` 与 `nextn_fc_hidden.weight` 按列拼成单一的 `NEXTN_EH_PROJ`，方便第 6 章 `graph_mtp` 用单次矩阵乘同时算完 `fc_embedding(e) + fc_hidden(h_s)`；
   - 把源仓库里合在一起的 `.indexer.index_qk_proj.weight` 拆回独立的 `INDEXER_Q_PROJ` 和 `INDEXER_K_PROJ`；
   - 把 Gemma 风格的 5 处零中心 RMSNorm 权重（`ple.norm_key/query/conv`、`indexer.q/k_layernorm`）统一 `+1` 校正，避免运行时重复加一。

## 2.2 `--lazy-mode auto` 的 4 GiB 阈值与 `--no-mmap` 隐蔽陷阱

GGUF 文件落盘后，`llama-server` 怎么做到既不把 10.73–20.27 GiB 的 PLE 表塞进显存，也不把它塞进主机 RAM？答案在 `common/arg.cpp`（L2696–2700）与 `src/llama-model.cpp`（L1887–2077、L3716） [[12]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/llama-model.cpp)：

- 模型加载器默认 `lazy_mode = LLAMA_LAZY_MODE_AUTO`（L3716）。在 `auto` 模式下，任何大于 **4 GiB** 的每层词嵌入张量（Qwen4 的 `per_layer_token_embd`，即便是 IQ4_NL 也超过 10 GiB）会被标上 `TENSOR_READ_LAZY`，进入单独的 `lazy` 上下文，通过操作系统 `mmap` 保留在磁盘文件映射里；推理时 `build_inp_ple()` 调用 `ggml_get_rows()` 按当前 token 的 n-gram 哈希行号触发按需缺页读入，**不计入 GPU 显存，也不一次性锁死主机 RAM**（只有热行会自然留在 OS page cache）。
- **极隐蔽的踩坑点（L1887–1892）**：看这一行源码 `if (ml.lazy.mode == LLAMA_LAZY_MODE_AUTO && !ml.use_mmap) { ml.lazy.mode = LLAMA_LAZY_MODE_OFF; }`。不少老脚本习惯在 Linux 上顺手给 `llama-server` 加一个 `--no-mmap` 以为能提速——在 Qwen4 上只要加了 `--no-mmap`，`lazy_mode` 就会**静默退化成 `OFF`**，10.73–20.27 GiB 的 PLE 表会被整张读进物理内存甚至顶爆显存/RAM！部署 Qwen4 时务必保持默认的 `mmap` 开启。

## 2.3 `qwen4exp.cpp` 的 `build_ple`：signed sqrt 门控与扩张短卷积

第 2 层的 PLE 并不是简单的“查表后直接加到隐状态”，看 `src/models/qwen4exp.cpp`（L1536–1640）的完整计算流 [[3]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/models/qwen4exp.cpp)：

1. **`build_inp_ple()`（L1536–1557）**：按 `(t-2, t-1, t)` 计算 `ple_n_heads = (3 - 1) × heads_per_ngram` 个行索引，经 `ggml_get_rows(model.per_layer_tok_embd, rows)` 从懒加载 mmap 表取出行向量，若带 FP8 `.scale` 则乘标量缩放，再拼成扁平输入 `emb`。
2. **四路 HC 分组 RMSNorm + signed square root 门控（L1567–1592）**：
   - `emb` 分别投射出 `key`（8192 维）与 `value`（2048 维）；
   - `key` 与当前四路残差 `hidden` 各自折成 `[2048, 4, T]` 做逐流分组 RMSNorm，按流求点积并除以 $\sqrt{2048}$ 得到标量分数 $s$；
   - 注意一个极易在复现时写错的非线性：门控之前对 $s$ 做 **带符号平方根** $\text{gate} = \sigma(\text{sgn}(s) \cdot \sqrt{\max(|s|, 10^{-6})})$，再把 `value` 沿 4 路广播后乘以 `gate`。
3. **扩张因果深度可分离卷积（L1599–1639）**：门控后的 `[8192, T]` 再做一次分组 RMSNorm，然后进 `kernel = 4`、`dilation = ngram_size = 3` 的因果深度卷积，每条序列需要维护 `hist = (4 - 1) × 3 = 9` 步历史状态（通过 `build_conv_state_at()` 拼接上一 ubatch 尾部，确保分块 prefill 与单次 prefill 数值完全等价）。在支持融合算子的后端上直接调 `ggml_conv_2d_dw_direct` 一条算子完成；不支持的后端自动回退到 `ggml_im2col + ggml_mul_mat`，最后过 `ggml_silu` 写回四路残差。

## 2.4 `llama-memory-hybrid-idx.cpp`：为什么 Indexer 必须并排存 `raw | pooled`

这是 llama.cpp 与 vLLM/SGLang 差距最大的一处底层设计。看 `src/models/qwen4exp.cpp`（L82–84、L895–1010）与 `src/llama-memory-hybrid-idx.cpp`（L52–66、L254–296、L619–700） [[3]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/models/qwen4exp.cpp) [[4]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/llama-memory-hybrid-idx.cpp)：

- `hparams.indexer_kpool_row = 2`（注释直写 `// raw key | pooled key`），因此 Indexer 缓存中每个 token cell 的宽度是 `128 × 2 = 256` 维（1 个 MQA KV 头），数据类型跟随主 KV 的 `type_k`。
- **为什么要花 2 倍空间同时存原始 key 和池化 key？** 因为 llama.cpp 的通用 KV 池必须支持任意位置的前缀删改（`seq_rm`）、跨序列拷贝（`seq_cp`）、位置平移（`seq_add`）以及任意长度的分块 `ubatch` 增量解码。`build_qsa_sel()` 的工作流程是：
  1. 先把新到达 token 的**未做 RoPE 的原始 key**（128 维）写进 cell 的 `raw` 半区；
  2. 每当凑满一个 `kpool = 4` token 的完整块（或 `mem_idx_stale_set` 标记该块因前缀编辑失效），就从 `raw` 半区拉出这 4 个 cell，求均值 `ggml_scale(..., 1/4)` 后再对块代表位置做 `build_rope()`，把结果散写进块代表 cell 的 `pooled` 半区；
  3. 打分阶段只读所有完整块的 `pooled` 半区，由 `ggml_lightning_indexer` 算出所有块的分数并取 top-512 块（`512 × 4 = 2,048` token），再强制拼上尚未凑满 4 token 的末尾 `kpool - 1 = 3` 个 `tail_idxs`（所以单步最多选出 `n_sel = 2,051` 个位置进稀疏注意力）。
- **状态持久化的向后兼容设计（L254–296）**：在 `state_write()` 保存会话快照到磁盘时，代码特意把 Indexer 段（标记 `[TAG_HYBRID_IDX_STATE]`）放在文件最末尾作为纯后缀；`state_read()` 恢复时如果半途失败，会显式清空三条缓存（主注意力、GDN 循环、Indexer），避免出现“主 KV 是新状态、Indexer 是旧垃圾”的半损坏上下文。

> **回到主线**：读完这四段源码，部署 Qwen4 的全部工程动作就不再是黑盒——`--no-mmap` 会静默关掉 4 GiB PLE 懒加载、`raw|pooled` 并排布局是为了保住 llama.cpp 灵活的增量前缀编辑与状态快照，而把 `type_k` 压成 `q8_0`/`q4_0` 是收紧这套并排缓存体积的唯一直接杠杆。

---

# 第 3 章 · 三笔缓存分开算：主 KV、并排 Indexer 与 F32 循环状态

在 `LCPP-22` 里混合模型只有两笔动态缓存（全注意 KV + GDN 循环态）。到了 Qwen4-35B-A3B，动态缓存拆成了**三笔**：10 层 QSA 主 KV、10 层并排 QSA Indexer 缓存，以及 30 层 GDN F32 循环状态（外加极小的 1 层 PLE 短卷积状态）。这三笔账已经完整合进共享脚本 `common/hybrid_ledger.py` 与 `common/dual_models.json` 中，随时可以在 CPU 上复算。

## 3.1 第一笔账：10 层 QSA 主 KV

10 层全注意力，每层 `n_head_kv = 2`，`head_dim = 256`，K/V 两份：

- **默认 F16（2 B/元素）**：$2 \times 10 \times 2 \times 256 \times 2 = \mathbf{20,480\text{ B/tok}}$（**20.000 KiB/tok**），1M 上下文占 **20.00 GiB**。
- **`-ctk q8_0 -ctv q8_0`（每 32 元素占 34 B，即 1.0625 B/元素）**：$20,480 \times (34 / 64) = \mathbf{10,880\text{ B/tok}}$（**10.625 KiB/tok**），1M 上下文占 **10.625 GiB**。
- **`-ctk q4_0 -ctv q4_0`（每 32 元素占 18 B，即 0.5625 B/元素）**：$20,480 \times (18 / 64) = \mathbf{5,760\text{ B/tok}}$（**5.625 KiB/tok**），1M 上下文占 **5.625 GiB**。

## 3.2 第二笔账：`raw|pooled` 并排 Indexer（固定占主 KV 的 1/4）

按第 2 章 `llama-memory-hybrid-idx.cpp` L56 的布局，10 层 QSA × 1 个 MQA 索引头 × 256 维（`128 raw + 128 pooled`），数据类型跟随 `-ctk`：

- **默认 F16**：$10 \times 1 \times 256 \times 2 = \mathbf{5,120\text{ B/tok}}$（**5.000 KiB/tok**），1M 上下文独占 **5.00 GiB**。
- **`-ctk q8_0`**：$10 \times 1 \times 256 \times (34 / 32) = \mathbf{2,720\text{ B/tok}}$（**2.656 KiB/tok**），1M 上下文占 **2.656 GiB**。
- **`-ctk q4_0`**：$10 \times 1 \times 256 \times (18 / 32) = \mathbf{1,440\text{ B/tok}}$（**1.406 KiB/tok**），1M 上下文占 **1.406 GiB**。

把它和 vLLM（`6f7845a`）、SGLang（`13e05b5`）摆在一起对比，为什么 llama.cpp 必须量化 KV 一眼就懂：

![同一 1M 上下文，llama.cpp F16 Indexer 并排存储让单流 KV 达 25 GiB](assets/23-qwen4-35b-a3b/fig-02.svg)

| 引擎与缓存配置 | 主 KV / tok | Indexer / tok | 合计 / tok | 64K 占用 | 256K 占用 | 1M（1,048,576）占用 |
|---|---|---|---|---|---|---|
| vLLM `6f7845a`（NVFP4 主 KV + FP8 Indexer） | 5,760 B | 320 B | **5.938 KiB** | 0.37 GiB | 1.48 GiB | **5.94 GiB** |
| llama.cpp `5303dd9`（`-ctk q4_0 -ctv q4_0`） | 5,760 B | 1,440 B | **7.031 KiB** | 0.44 GiB | 1.76 GiB | **7.03 GiB** |
| llama.cpp `5303dd9`（`-ctk q8_0 -ctv q8_0`） | 10,880 B | 2,720 B | **13.281 KiB** | 0.83 GiB | 3.32 GiB | **13.28 GiB** |
| SGLang `13e05b5`（BF16 主 KV + FP8 Indexer） | 20,480 B | 320 B | **20.313 KiB** | 1.27 GiB | 5.08 GiB | **20.31 GiB** |
| llama.cpp `5303dd9`（默认 F16） | 20,480 B | 5,120 B | **25.000 KiB** | 1.56 GiB | 6.25 GiB | **25.00 GiB** |

看这组对照有两个直接结论：第一，**不加 `-ctk/-ctv` 时，llama.cpp 的 25.00 KiB/tok 是三套引擎里最胖的**，光 1M 的 Indexer 就要 5.00 GiB（比 vLLM/SGLang 的 0.31 GiB 胖 16 倍）；第二，**只要加上 `-fa on -ctk q8_0 -ctv q8_0`，llama.cpp 的总 KV 反而压到了 13.281 KiB/tok，比默认 BF16 主 KV 的 SGLang（20.313 KiB/tok）省下 34.6% 显存**；切到 `q4_0` 更能压到 7.031 KiB/tok，逼近 vLLM 的原生 NVFP4 水平！

## 3.3 第三笔账：30 层 GDN F32 循环状态与回滚快照倍增

与 `LCPP-22` 一样，llama.cpp 把 GDN 线性注意力的状态张量保持在 **F32（4 字节）** 以守住超长上下文的递推数值稳定性：

- 每层 SSM 状态元素数：$s = 32 \times 128 \times 128 = 524,288$；
- 每层因果卷积状态元素数：$r = (4 - 1) \times (32 \times 128 + 2 \times 16 \times 128) = 3 \times 8,192 = 24,576$；
- 30 层合计单槽字节：$30 \times (524,288 + 24,576) \times 4 = 65,863,680\text{ B} = \mathbf{62.8125\text{ MiB/槽}}$（约 0.061 GiB）。

再叠加并发槽 `-np` 与 MTP 草稿回滚快照（`mtp + 1` 份状态，验证被拒时必须能回退到被接受的那个 token 状态）：

| 配置 | 单槽循环态 | 槽数倍率 `np × (mtp + 1)` | 总循环态显存 |
|---|---|---|---|
| `-np 1`，不开 MTP | 62.8125 MiB | × 1 | **0.061 GiB** |
| `-np 1`，开 `--draft-max 3`（MTP） | 62.8125 MiB | × 4 | **0.245 GiB** |
| `-np 2`，开 `--draft-max 3`（MTP） | 62.8125 MiB | × 8 | **0.491 GiB** |
| `-np 4`，开 `--draft-max 3`（MTP） | 62.8125 MiB | × 16 | **0.981 GiB** |

相比 `LCPP-22` 的 Qwen3.8-27B（单槽 149.63 MiB、开 `mtp=3` 占 0.584 GiB），Qwen4-35B-A3B 的循环态还不到前者一半，在单槽个人/工作站部署里几乎不构成瓶颈。

## 3.4 硬前提：量化 KV 必须配 `-fa on`

与 `LCPP-22` §6.4 相同，llama.cpp 中启用量化 V 缓存（`-ctv q8_0` 或 `-ctv q4_0`）**必须同时打开 Flash Attention（`-fa on`）**。忘了 `-fa on` 时，要么启动直接报错拒绝量化 V 缓存，要么被迫退回 F16，整本长上下文显存账立刻失效。所以本章全部脚本都把 `-fa on` 作为固定标配写死。

> **回到主线**：算清“主 KV + 1/4 体积的并排 Indexer + 62.8125 MiB/槽循环态”三笔账后，`-fa on -ctk q8_0 -ctv q8_0`（13.281 KiB/tok）成为 32–96 GB 单卡默认甜点，`-ctk q4_0 -ctv q4_0`（7.031 KiB/tok）则是 24 GB 卡与 32 GB 逼近 1M 的兜底抓手。

---

# 第 4 章 · 两套 GGUF 拆账：`unsloth` 2-shard 与 `ggml-org` 3-shard

2026-12-11 我们通过 Hugging Face `?blobs=true` 接口核对了两个主流公开 GGUF 仓库的精确字节 [[5]](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) [[6]](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)。两家的核心差异不只是量化方法（Unsloth Dynamic v3.1 vs 标准 K-quant），更在于**怎么切分 20.48B PLE n-gram 表**。

![unsloth 拆出 PLE 独立分片后，UD-Q4_K_M 主干仅 22.04 GiB 可装进单卡](assets/23-qwen4-35b-a3b/fig-03.svg)

## 4.1 两个仓库的全部实测字节对照表

| 发布者与量化档位 | 常驻主干（shard 1 或 3 片合计） | 独立 PLE 磁盘分片（shard 2） | 总磁盘占用 | 配套 sidecar 实测字节 |
|---|---|---|---|---|
| `unsloth` `UD-Q4_K_M`（2-shard） | **22.04 GiB**（23,664,328,800 B） | **10.73 GiB**（11,520,258,240 B） | 32.77 GiB | `mmproj-BF16`: **0.841 GiB**（903,388,288 B） |
| `unsloth` `UD-Q4_K_XL`（2-shard） | **23.02 GiB**（24,719,106,144 B） | **10.73 GiB**（11,520,258,240 B） | 33.75 GiB | 同上 |
| `unsloth` `UD-Q6_K`（2-shard） | **27.18 GiB**（29,186,981,984 B） | **20.27 GiB**（21,763,040,000 B） | 47.45 GiB | 同上 |
| `unsloth` `Q8_0`（2-shard） | **35.61 GiB**（38,232,743,776 B） | **20.27 GiB**（21,763,040,000 B） | 55.87 GiB | 同上 |
| `ggml-org` `Q2_K`（3-shard 合计） | **25.95 GiB**（含 IQ4_NL PLE） | 运行时 `--lazy-mode auto` 懒加载 | 25.95 GiB | `mmproj-Q8_0`: **0.572 GiB**（614,194,208 B） |
| `ggml-org` `Q4_K_M`（3-shard 合计） | **30.64 GiB**（含 IQ4_NL PLE） | 运行时 `--lazy-mode auto` 懒加载 | 30.64 GiB | `mtp-Q4_0`: **1.013 GiB**（1,087,188,640 B） |
| `ggml-org` `Q8_0`（3-shard 合计） | **45.64 GiB**（含 IQ4_NL PLE） | 运行时 `--lazy-mode auto` 懒加载 | 45.64 GiB | `mtp-Q8_0`: **1.869 GiB**；`mtp-BF16`: **3.505 GiB** |

看表能看出三个关键差别：

1. **`unsloth` 的 2-shard 设计对离线算账最友好**：shard 1 装全部常驻主干，shard 2 单独装 PLE 表（Q4 档配 10.73 GiB 4-bit 级别 PLE，Q6/Q8 档配 20.27 GiB 8-bit 级别 PLE），并且 Unsloth 官方指南支持在不同主量化档和不同精度 PLE 分片之间自由混搭（Engram mix-n-match） [[13]](https://unsloth.ai/docs/models/qwen4)。
2. **`ggml-org` 的 3-shard 体积略小且自带官方三档 MTP sidecar**：`ggml-org` 把 PLE 统一压成 IQ4_NL（约 10–11 GiB），所以 `Q4_K_M` 三片总磁盘只有 30.64 GiB（比 `unsloth` `UD-Q4_K_M` 少 2.13 GiB），运行时 `--lazy-mode auto` 同样不会把 PLE 锁进显存；它最大的不可替代资产是仓库内直接提供的 **`mtp-Qwen4-35B-A3B-{Q4_0,Q8_0,BF16}.gguf`** 三个独立 MTP sidecar，和 `graph_mtp` 天生对齐。
3. **实战混搭推荐**：日常单卡推荐下 **`unsloth` 的 2-shard 主模型**（主干字节清晰、动态重要层保精度，如 32 GB 下 `UD-Q4_K_M` 22.04 GiB，48 GB 下 `UD-Q6_K` 27.18 GiB，96 GB 下 `Q8_0` 35.61 GiB），再配 **`ggml-org` 的 `mtp-Q4_0`（1.013 GiB）或 `mtp-Q8_0`（1.869 GiB）** 跑 `graph_mtp`，视觉按显存余量选 `ggml-org` `mmproj-Q8_0`（0.572 GiB）或 `unsloth` `mmproj-BF16`（0.841 GiB）。

## 4.2 NVMe 磁盘前提与下载示例

`--lazy-mode auto` 不是魔法——它把 10.73–20.27 GiB 的内存占用转换成了**对磁盘文件的随机 2 KiB–4 KiB 页读取**。部署前务必核对两条存储底线：

- **必须放在本地 NVMe SSD（PCIe 3.0/4.0+）上**，不要把 GGUF 挂在机械硬盘（HDD）或高延迟网络挂载（NFS/SMB）上。每解码 1 个 token，第 2 层 PLE 要查多个 n-gram 哈希行；遇到冷词缺页时，NVMe 随机读耗时约 50–100 微秒，而机械盘单次寻道 5–10 毫秒，会把单流解码直接拖死到个位数 tok/s。
- **给操作系统留 2–4 GiB 空闲 RAM 做 page cache**：自然语言和代码里的常见 bigram/trigram 高度集中（Zipf 分布），跑完几轮对话后，高频 n-gram 页会稳定留在 Linux/macOS 的 page cache 里，后续命中几乎零磁盘 I/O。

用 `huggingface-cli` 拉取 32 GB 卡推荐混搭组合（注意 2-shard 两个文件必须放在同一目录，启动 `-m` 时只传 `00001-of-00002`）：

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  mmproj-BF16.gguf \
  --local-dir ./models/qwen4-unsloth

hf download ggml-org/Qwen4-35B-A3B-GGUF \
  mtp-Qwen4-35B-A3B-Q4_0.gguf \
  --local-dir ./models/qwen4-ggml-sidecar
```

> **回到主线**：选 `unsloth` 2-shard 把常驻主干与磁盘 PLE 在文件级分开，再混搭 `ggml-org` 的 `mtp-Q4_0`/`mtp-Q8_0` sidecar 并把目录落盘在本地 NVMe SSD 上，既能算准显存又能吃满主干已合入的投机加速。

---

# 第 5 章 · 四档单卡精准堆叠：24 / 32 / 48 / 96 GB 逐项拆账与 `-ot` 切层公式

现在把第 3 章的缓存单价和第 4 章的权重字节喂进 `common/hybrid_ledger.py` 与 `23-qwen4-35b-a3b/plan.py`，逐张卡核出常驻显存堆叠和最长上下文。统一预算模型沿用 `LCPP-22`：可用预算 = `显卡标称 GiB - 1.0 GiB`（留给桌面/驱动余量），固定开销保守预估 `compute buffer = 0.500 GiB`、`CUDA 上下文 = 0.500 GiB`；全部为**上机前字节推算**，实际开机仍须用 `llama-fit-params -fitp on` 校准。

![按 24 / 32 / 96 GB 显存分三档：PLE 走磁盘 mmap，专家与 KV 按显存留边](assets/23-qwen4-35b-a3b/fig-04.svg)

## 5.1 六组主流落点与最长上下文对比

![32 GB 单卡全功能最长开 462K–874K，48 GB 与 96 GB 均跑满 1M](assets/23-qwen4-35b-a3b/fig-06.svg)

| 卡型与场景（`unsloth` + `--lazy-mode auto`，`np=1`） | 固定常驻项 | 预算 (`card - 1`) | PLE 留盘 | 能否全上卡 | 最长上下文（256 对齐） |
|---|---|---|---|---|---|
| 24 GB 卡 `UD-Q4_K_M` 纯文本（`q4_0` KV） | **23.10 GiB** | 23.00 GiB | 10.73 GiB | **超出（需 `-ot`）** | 0（须卸后 8–16 层专家到 CPU） |
| 32 GB 卡 `UD-Q4_K_M` 纯文本（`q8_0` KV） | **23.10 GiB** | 31.00 GiB | 10.73 GiB | **OK** | **623,616 token（623.6K）** |
| 32 GB 卡 `UD-Q4_K_M` + `mmproj` + `mtp-Q4_0` (`mtp=3`, `q8_0` KV) | **25.14 GiB** | 31.00 GiB | 10.73 GiB | **OK** | **462,592 token（约 462K / 462.6K）** |
| 32 GB 卡 `UD-Q4_K_XL` + `mmproj` + `mtp-Q4_0` (`mtp=3`, `q8_0` KV) | **26.12 GiB** | 31.00 GiB | 10.73 GiB | **OK** | **385,024 token（385.0K）** |
| 32 GB 卡 `UD-Q4_K_M` + `mmproj` + `mtp-Q4_0` (`mtp=3`, `q4_0` KV) | **25.14 GiB** | 31.00 GiB | 10.73 GiB | **OK** | **873,984 token（874.0K）** |
| 48 GB 卡 `UD-Q6_K` + `mmproj` + `mtp-Q8_0` (`mtp=3`, `q8_0` KV) | **31.14 GiB** | 47.00 GiB | 20.27 GiB | **OK** | **1,048,576 token（1048.6K，满 1M）** |
| 96 GB 卡 `Q8_0` + `mmproj` + `mtp-Q8_0` (`mtp=3`, `q8_0` / F16 KV) | **39.56 GiB** | 95.00 GiB | 20.27 GiB | **OK** | **1,048,576 token（1048.6K，满 1M）** |

## 5.2 32 GB 甜点卡（RTX 5090）：8 行逐项显存堆叠

对个人和单机工作站来说，**32 GB RTX 5090 是 Qwen4-35B-A3B 在 llama.cpp 里的真正甜点卡**。把全功能方案（`UD-Q4_K_M` + `mmproj-BF16` + `mtp-Q4_0` `mtp=3`）在日常 64K（`q8_0` KV）和重度长文 256K（`q4_0` KV）下的 8 项显存展开如下（直接来自 `plan.py` 实跑输出）：

| 堆叠项 | 32G 日常 64K 全功能 (`q8_0` KV) | 32G 长文 256K 全功能 (`q4_0` KV) | 32G 纯文本 64K (`q8_0` KV) |
|---|---|---|---|
| 1. 常驻主干权重（`unsloth` `UD-Q4_K_M` shard 1） | 22.039 GiB | 22.039 GiB | 22.039 GiB |
| 2. 10 层 QSA 主 KV | 0.664 GiB | 1.406 GiB | 0.664 GiB |
| 3. 10 层 QSA Indexer 缓存（`raw\|pooled`） | 0.166 GiB | 0.352 GiB | 0.166 GiB |
| 4. 30 层 GDN 循环状态（F32，`1 × (mtp+1)` 槽） | 0.245 GiB（×4） | 0.245 GiB（×4） | 0.061 GiB（×1） |
| 5. `compute buffer`（保守假设） | 0.500 GiB | 0.500 GiB | 0.500 GiB |
| 6. `CUDA 上下文`（保守假设） | 0.500 GiB | 0.500 GiB | 0.500 GiB |
| 7. `mmproj-BF16` 视觉塔 | 0.841 GiB | 0.841 GiB | 0 |
| 8. `mtp-Qwen4-35B-A3B-Q4_0` 独立投机头 | 1.013 GiB | 1.013 GiB | 0 |
| **常驻显存合计 / 预算 31.00 GiB** | **25.97 GiB（余 5.03 GiB）** | **26.90 GiB（余 4.10 GiB）** | **23.93 GiB（余 7.07 GiB）** |
| **NVMe 磁盘 PLE（`--lazy-mode auto`）** | 10.73 GiB | 10.73 GiB | 10.73 GiB |

日常 64K 下还有 **5.03 GiB** 充裕余量——想换精度更高的 `UD-Q4_K_XL`（主干 23.021 GiB，64K 全功能合计 26.95 GiB，最长上下文 385.0K）或开 `-np 2` 双并发都游刃有余。

## 5.3 48 GB 与 96 GB 单卡：轻松跑满 1,048,576 token

- **48 GB 单卡（RTX A6000 / L40S / RTX 6000 Ada）**：选 `UD-Q6_K`（常驻主干 27.182 GiB，磁盘 PLE 20.27 GiB）+ `mmproj-BF16`（0.841 GiB）+ `mtp-Q8_0`（1.869 GiB）+ `q8_0` KV。开 **256K** 上下文总计仅 **34.46 GiB**；直接拉满 **1,048,576（1M）** 上下文时，主 KV 10.625 GiB + Indexer 2.656 GiB，全栈总计 **44.42 GiB**，稳稳落在 47.00 GiB 预算以内！
- **96 GB 单卡（RTX PRO 6000 Blackwell）**：直接上 `Q8_0`（常驻主干 35.607 GiB，磁盘 PLE 20.27 GiB）+ `mmproj-BF16` + `mtp-Q8_0`。拉满 1M 上下文时，配 `q8_0` KV 总计 **52.84 GiB**；**哪怕不开 KV 量化直接跑原生 F16 KV（主 KV 20.000 GiB + Indexer 5.000 GiB），满 1M 总计也只有 64.56 GiB**，离 95.00 GiB 预算还空着整整 30 GiB，够开多槽 `-np` 并发。

## 5.4 24 GB 单卡（RTX 4090 / 3090）精确 `-ot` 专家切层公式

为什么 24 GB 单卡装不下 `UD-Q4_K_M` 全上卡？看固定项账单：22.039 GiB（主干）+ 0.061 GiB（GDN 1 槽）+ 0.500 GiB（compute）+ 0.500 GiB（CUDA ctx）= **23.10 GiB**，连 1 个 token 的 KV 还没分就已经超出 23.00 GiB 预算。

好在 Qwen4-35B-A3B 是 MoE，绝不需要用 `-ngl` 把整层注意力连带 GDN 一起踢回 CPU——**只需用 `-ot` 把后若干层的路由专家张量（`ffn_.*_exps.weight`）留在 CPU 内存里，所有 40 层的注意力、GDN、共享专家和路由门全留在 GPU**。算一下单层路由专家体积：

- 每层 256 个路由专家，每个专家 3 个矩阵（gate/up/down，形状 `2048 × 512`），单层路由专家参数量 = $256 \times 3 \times 2048 \times 512 = 805,306,368$；
- 在 `UD-Q4_K_M` 约 4.85 bit/param 口径下，**每层路由专家占显存约 `0.455 GiB`**（40 层合计约 18.19 GiB；同理 `UD-Q6_K` 约 `0.615 GiB/层`，`Q8_0` 约 `0.797 GiB/层`）。

按 `0.455 GiB/层` 立刻算出 24 GB 卡的精确切层方案：

- **紧凑切法（保速度优先，卸后 8 层 `blk.3[2-9]`）**：腾出 $8 \times 0.455 \approx \mathbf{3.64\text{ GiB}}$，常驻显存降到约 19.46 GiB，留出 3.54 GiB 轻松开 64K `q4_0` KV（0.44 GiB）乃至 256K `q4_0` KV（1.76 GiB），只有 20% 的层走 CPU MoE 计算；
- **保守切法（`run_24g.sh` 默认，卸后 16 层 `blk.(2[4-9]|3[0-9])`）**：腾出 $16 \times 0.455 \approx \mathbf{7.28\text{ GiB}}$，常驻降到约 15.82 GiB，哪怕驱动开销偏高或要挂 `mmproj` 也不会 OOM；
- **最省心的上机定稿法**：不要靠肉眼猜切 8 层还是 12 层，上机第一步直接跑 **`llama-fit-params -fitp on`**，让 llama.cpp 读取本机真实剩余显存自动算出一份最优 `-ot` 正则，再回填进你的 `run_24g.sh`。

> **回到主线**：用 `hybrid_ledger.py` 拉完四档单卡的 8 行堆叠，结论一清二楚——32 GB 卡全上卡全功能开 64K–874K，48/96 GB 卡轻松拉满 1M，24 GB 卡按每层 0.455 GiB 精确切掉后 8–16 层路由专家即可稳稳落地。

---

# 第 6 章 · 投机解码：`graph_mtp` 源码走读与 DFlash2（PR `#33695`）现状

Qwen4-35B-A3B 自带 1 层全注意力 MTP 投机头，和 `LCPP-22` 里 Qwen3.8-27B 相同，**不开投机解码等于白白浪费了模型自带的加速杠杆**。不同的是，llama.cpp 在 Qwen4 上已经把 `graph_mtp` 完整合进了主干（`b12969+`），而且采用了独立的 sidecar 文件加载方式。

## 6.1 `graph_mtp` 源码怎么吃下 8192 维四路 HC 隐状态

看 `src/models/qwen4exp.cpp`（L591–684）的 `llama_model_qwen4exp::graph_mtp` 实现 [[3]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/models/qwen4exp.cpp)：

1. **校验与输入（L593–625）**：断言 `n_layer_nextn == 1` 且 `n_embd_out() == n_embd * hc = 8192`。每次草稿步同时接收目标模型（或上一草稿步）吐出的四路 HC 隐状态 `h`（`[8192, T]`）与候选 token 的嵌入 `tok_embd`（`[2048, T]`）。
2. **四路共享单发矩阵乘融合（L643–655）**：分别对 `h` 做 `hnorm` 折成 `[2048, 4, T]`、对 `tok_embd` 做 `enorm` 后沿第 1 维复制 4 份成 `[2048, 4, T]`，按第 0 维拼成 `[4096, 4, T]`，展平为 **`[4096, 4·T]`** 后过第 2 章转换期拼好的单块权重 `layer.nextn.eh_proj`——用一次大矩阵乘替代 `n_tokens` 次零碎小矩阵乘，产出 `[2048, 4, T]` 的四路草稿残差 `res_hc`。
3. **带 QSA 索引器的单层全注意 + MoE（L633–665）**：如果主模型启用了 QSA `kpool`，草稿图同步断言 `get_idx()->get_n_kv() == get_attn()->get_n_kv()` 并构造 `inp_kpool`，再依次过 `build_hc_mix` → `build_layer_attn` → `build_hc_combine` 与 FFN。
4. **双输出闭环（L668–684）**：把四路残差展平存成 `res->t_h_nextn` 供下一步草稿继续迭代（`--draft-max 3` 连续跑 3 步），同时经 `hc_head` 压回 2048 维送入共享 `model.output` 出草稿 logits。

## 6.2 三档 MTP sidecar 选型与循环态快照账

`ggml-org/Qwen4-35B-A3B-GGUF` 直接提供了三档转换好的独立 MTP sidecar，按主模型精度就近配对即可（已写入 `23-qwen4-35b-a3b/plan.py` 的 `mtp_sidecar_for()`）：

| MTP sidecar 文件名 | 实测字节 | 推荐搭配的主模型档位 | 说明 |
|---|---|---|---|
| `mtp-Qwen4-35B-A3B-Q4_0.gguf` | **1.013 GiB（约 1.01 GiB）** | `UD-Q4_K_M` / `UD-Q4_K_XL`（32 GB 卡） | 体积最小，叠加 4 槽循环态共增 1.20 GiB |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` | **1.869 GiB（约 1.87 GiB）** | `UD-Q6_K` / `Q8_0`（48 GB / 96 GB 卡） | 精度更贴近原头，接受率损失小 |
| `mtp-Qwen4-35B-A3B-BF16.gguf` | **3.505 GiB** | 96 GB 卡科研/精度对齐对照 | 体积偏大，常规部署选 `Q8_0` 即可 |

再次提醒状态账：设 `--draft-max 3` 时，GDN 循环状态必须为每个并发槽保留 `3 + 1 = 4` 份快照（单槽从 62.8125 MiB 涨到 **251.25 MiB**，约 0.245 GiB），以确保任意一个草稿位被目标模型拒绝时，GDN 矩阵能够无损回滚到最后一个被接受 token 的精确状态。**我们不在这里编造 `graph_mtp` 在 llama.cpp 上的固定加速倍数**——不同量化、不同任务（代码补全 vs 创意写作）的接受率差异显著，请以第 9 章冒烟验收中本机实测的接受长度为准。

## 6.3 外挂块扩散 DFlash2（PR `#33695`）的真实边界

在 SGLang 篇（`SGL-26`）里，外挂块扩散草稿 `RadixArk/Qwen4-35B-A3B-Dflash2` 在 RTX PRO 6000 上把 ShareGPT 单流推到了 320.3 tok/s。在 llama.cpp 这边，`unsloth` 仓库虽然已经提前传了 `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`，但对应的 llama.cpp 支持 **PR `#33695` 截至 2026-12-11 仍处于 Open 状态，尚未合入 `master`** [[10]](https://github.com/ggml-org/llama.cpp/pull/33695)。

PR `#33695` 描述中贴出的初步实测很能说明 DFlash2 的脾气：在**代码生成**场景下解码速度从 **199 tok/s 涨到 428 tok/s（+115%）**，而在**散文写作**场景下反而从 **200 tok/s 微降到 196 tok/s（-2%）**。原因很朴素——块扩散一次并行猜 8 个 token，遇到结构化、语法约束强的代码时整块接受率高，遇到高熵开放式散文时如果前几个 token 没猜中，多算的 8 位置验证反而成了负优化。在 PR `#33695` 正式合入主干并经过多负载验证前，生产部署请稳定使用主干已合入的 `graph_mtp`。

> **回到主线**：当前在 llama.cpp 主干上跑 Qwen4 投机解码，认准已合入的 `graph_mtp` 配 `ggml-org` `mtp-Q4_0`/`mtp-Q8_0` sidecar（总增量仅 1.2–2.1 GiB），把仍在 Open 状态的 DFlash2 PR `#33695` 留作未来追踪项。

---

# 第 7 章 · MoE 的 decode 速度账：为什么不能用整文件除以带宽

在 `LCPP-22` 里，稠密 27B 模型的单流 decode 速度上限算起来很直接：每吐 1 个 token 要把整个 15–16 GiB 权重文件从显存读一遍，拿硬件带宽除以权重文件大小就是第一性原理天花板。但到了 Qwen4-35B-A3B，如果你把同样的公式套到 `common/hybrid_ledger.py` 上，代码里的 `tg_bound()` 会直接对你抛 `ValueError`——**这正是我们刻意写下的防错护栏**。

## 7.1 为什么整文件除以带宽会错出 11 倍

Qwen4-35B-A3B 的 `UD-Q4_K_M` 常驻主干是 **22.04 GiB**（含 PLE 总文件 32.77 GiB），但每解码 1 个 token，每层 256 个路由专家里**只激活 top-8 个**（加上 1 个共享专家，合计每层只读 9/257 ≈ 3.5% 的专家权重）：

- 40 层激活专家参数：$40 \times (8 + 1) \times 3 \times 2048 \times 512 \approx \mathbf{1.13\text{B}}$；
- 加上常驻每步都算的 30 层 GDN、10 层 QSA、40 层 HC 与归一化、主词表 `lm_head`（248,320 × 2048 ≈ 0.51B），单步激活参数合计约 **~3B**（其中 `lm_head`、GDN、QSA 等非专家权重通常保留更高精度，如 Q6_K/Q8_0/BF16）；
- 因此单步实际从显存读取的权重字节不是 22.04 GiB，而是估算约 **`2.0 GB`（`UD-Q4_K_M`）**、**`2.7 GB`（`UD-Q6_K`）** 或 **`3.4 GB`（`Q8_0`）**——比整文件小了近 **11 倍**！

## 7.2 四类本地硬件的单流 decode 理论带宽天花板（估算，非实测）

按 `UD-Q4_K_M` 单步约 **2.0 GB** 激活权重读量（不计长上下文 KV 读量、不开 MTP），算出四类常见本地硬件的理论带宽天花板：

![按 3B 激活（约 2.0 GB/步）估算，UD-Q4_K_M 带宽上限从 45 到 896 tok/s](assets/23-qwen4-35b-a3b/fig-07.svg)

| 硬件平台 | 标称显存/内存带宽 | `UD-Q4_K_M` (~2.0 GB/步) 理论上限 | `UD-Q6_K` (~2.7 GB/步) 理论上限 | `Q8_0` (~3.4 GB/步) 理论上限 |
|---|---|---|---|---|
| RTX 5090 / RTX PRO 6000 (GDDR7) | **1,792 GB/s** | **896 tok/s** | 664 tok/s | 527 tok/s |
| RTX 4090 24G (GDDR6X，未扣 `-ot` 惩罚) | **1,008 GB/s** | **504 tok/s** | 373 tok/s | 296 tok/s |
| Apple M4 Max 统一内存 | **546 GB/s** | **273 tok/s** | 202 tok/s | 161 tok/s |
| 双通道 DDR5 CPU（约 90 GB/s） | **90 GB/s** | **45 tok/s** | 33 tok/s | 26 tok/s |

## 7.3 为什么实测速度一定会从天花板往下打折

在 `LCPP-22` 的稠密 27B 上，短上下文单流 decode 往往能吃到标称带宽的 70%–85%；但在 Qwen4-35B-A3B 这类细粒度 MoE + 混合注意力 + 磁盘 PLE 上，**实测往往只会落到理论带宽天花板的 30%–60%**，原因有四条，排查慢速时请按这个顺序查：

1. **细粒度小 GEMM 与 kernel 发射开销**：每个专家中间维只有 512，40 层 × top-8 路由 + 30 层 GDN + 4 路 HC 混合，导致单步 decode 的小 kernel 数量多，显存带宽利用率天然低于大稠密矩阵。
2. **24 GB 卡 `-ot` 跨 PCIe 专家计算的硬减速**：一旦用 `-ot` 把后 8–16 层路由专家放到 CPU，这几层的激活必须走 PCIe 传到主机由 DDR5（90 GB/s）算完再传回 GPU。如果 16 层（40% 的层）走 CPU，整机速度会被 CPU 内存带宽拽住，实测通常会掉到全上卡的 1/3 到 1/2——这也是为什么 24 GB 卡应尽量用 `llama-fit-params` 找到“最小可行的卸载层数”，而不是上来就切掉一半层。
3. **NVMe PLE 冷启动页缺页**：刚启动跑前 1–2 条请求时，OS page cache 还是空的，冷门 n-gram 触发磁盘随机读会略拉高步时；热身几轮后命中率上升，延迟会自然收敛。
4. **长上下文时的 QSA 索引与稀疏 KV 读取**：因为 QSA 把主注意力计算封顶在 top-2,048 token（`n_sel = 2,051`），所以长上下文下主 KV 读量不会随长度线性爆炸；但 **Indexer 打分仍要扫描所有 `n_pool = L / 4` 个块代表**（1M 上下文共 262,144 个池化 128 维向量，`q8_0` 下 10 层共约 340 MB），因此在 256K–1M 超长上下文下，单步 decode 速度仍会被 Indexer 扫描读量逐步拉低。

> **回到主线**：算 MoE 速度必须按 ~3B 激活字节（约 2.0–3.4 GB/步）而非整文件，并清醒接受 30%–60% 的细粒度内核折扣；在 24 GB 卡上，每少切 1 层 `-ot` 到 CPU 都是真金白银的解码速度收益。

---

# 第 8 章 · 模板、思考控制、两套采样参数与多模态（图/长视频）接入

Qwen4-35B-A3B 的对话格式、思考控制与采样参数全部不同于早期 Qwen2.5/Qwen3，在 `llama-server` 里漏传一个 `--jinja` 或把思考与非思考的 `presence_penalty` 搞反，都会立刻体现为回复复读或思维链混进正文。

## 8.1 必须开 `--jinja` 与四档 `reasoning_effort`

llama.cpp 已在主干内置官方模板 `models/templates/Qwen4-35B-A3B.jinja`，启动 `llama-server` 时建议显式带上 **`--jinja`**（开启 Jinja 模板引擎并正确处理工具调用与思考块）。和上游 Hugging Face 模型卡一致，Qwen4-35B-A3B 默认运行在思考模式（`reasoning_effort = "high"`，`preserve_thinking = True`） [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B) [[14]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/models/templates/Qwen4-35B-A3B.jinja)：

- **`xhigh`**：复杂规划、数学/架构深度推理；
- **`high`（默认）**：日常代码、分析与工具调用；
- **`low`**：快响应、少量思考；
- **`off`**（等价于 `chat_template_kwargs: {"enable_thinking": false}`）：完全关闭思考直接作答。

两条和客户端强相关的行为细节：第一，哪怕设成 `high` 或 `low`，**模型也可能自行判断问题足够简单而直接跳过思考输出答案**（客户端不要把 `reasoning_content` 为空当报错）；第二，多轮 Agent 任务默认 `preserve_thinking = True`，回传历史 `assistant` 消息时请一并带上上一轮的 `reasoning_content`，否则多轮连贯推理能力会明显下滑；另外不要盲目为了省单轮耗时把多轮 Agent 降到 `low`——上游文档明确提醒，分析不足导致的工具出错与反复重试往往拉高总体完成时间与总 token 消耗 [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)。

## 8.2 官方两套采样参数与 `llama-server` 参数映射

Qwen 团队为思考模式和非思考模式给出了完全不同的采样推荐，注意其中 `presence_penalty` 从 **0.0** 跳到 **1.5** 是防止非思考模式复读的关键开关 [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)：

| 采样参数 | `llama-server` CLI 标志 | OpenAI API 请求字段 | 思考模式（默认） | 非思考模式（`off`） |
|---|---|---|---|---|
| `temperature` | `--temp` | `temperature` | **1.0** | **0.7** |
| `top_p` | `--top-p` | `top_p` | **0.95** | **0.80** |
| `top_k` | `--top-k` | `extra_body={"top_k": 20}` | **20** | **20** |
| `min_p` | `--min-p` | `extra_body={"min_p": 0.0}` | **0.0** | **0.0** |
| `presence_penalty` | `--presence-penalty` | `presence_penalty` | **0.0** | **1.5** |
| `repetition_penalty` | `--repeat-penalty` | `extra_body={"repeat_penalty": 1.0}` | **1.0** | **1.0** |

关于 `max_tokens`（或 `-n`）：思考 token 和最终答复共用输出额度。如果跑的是长链路 Agent 任务且显存允许开大 `-c`，Qwen 官方最佳实践建议在支持分开限流的框架下把思考预算给到 **262,144 token**、最终答复给到 **131,072 token**；在单机 `llama-server` 日常 64K 场景下，建议单次请求 `max_tokens` 至少给到 4,096–8,192，以免思考还没吐完 `</think>` 就被截断导致 `content` 为空。

## 8.3 看图与长视频输入口径

在 `llama-server` 启动命令加上 `--mmproj mmproj-BF16.gguf`（`unsloth` 0.841 GiB）或 `--mmproj mmproj-Qwen4-35B-A3B-Q8_0.gguf`（`ggml-org` 0.572 GiB）后，`/v1/chat/completions` 接口直接兼容 OpenAI 的 `image_url`（支持公网 URL 或 `data:image/png;base64,...`）。上游模型卡额外给了一条针对**小时级长视频理解**的说明：仓库默认 `video_preprocessor_config.json` 为了照顾纯文本与静图速度，对视频分辨率采样偏保守；如果专门做长视频理解（需上游预处理器或支持视频帧输入的客户端），官方建议把 `longest_edge` 调到 **`469,762,048`**（`shortest_edge: 4096`，约对应 **224K 视频 token**）以获得更高帧率采样 [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)。

> **回到主线**：本地接入 `llama-server` 记住三件套——启动带 `--jinja` 与可选 `--mmproj`，请求端严格按思考（`temp=1.0, top_p=0.95, presence_penalty=0.0`）与非思考（`temp=0.7, top_p=0.80, presence_penalty=1.5`）两套参数切换，多轮对话把 `reasoning_content` 原样带回。

---

# 第 9 章 · 可复制启动脚本、`-v` 启动日志核对、排障清单与诚实边界

把前面 8 章全部收拢成一个四步可复现的上机闭环：验版本与 NVMe → 离线 `plan.py` 算账 + `llama-fit-params` 实测 → 核对 7 行 `-v` 日志 → 跑双模式与看图冒烟。

![Qwen4-35B-A3B 在 llama.cpp 的四步上机与验收闭环](assets/23-qwen4-35b-a3b/fig-08.svg)

## 9.1 四档可复制启动命令与预检步骤

先在无 GPU 或本机环境跑一遍离线规划器与全部单元测试，确认本地脚本与共享账本无误：

```bash
cd 23-qwen4-35b-a3b
python3 -m unittest test_plan -v
python3 plan.py --matrix
python3 plan.py --card 32 --quant UD-Q4_K_M --kv q8_0 --ctx 65536 --mtp 3 --mmproj
python3 plan.py --card 48 --quant UD-Q6_K --kv q8_0 --ctx 1048576 --mtp 3 --mmproj
python3 plan.py --card 96 --quant Q8_0 --kv q8_0 --ctx 1048576 --mtp 3 --mmproj
```

上机前先跑一遍 `llama-fit-params -fitp on` 拿到本机驱动和显存下的真实分配建议，再按卡型启动（注意目录里的 `run_32g.sh` 和 `run_24g.sh` 已经封装好常用参数）：

32 GB 单卡（RTX 5090，全功能 64K，`UD-Q4_K_M` + `mmproj` + `mtp-Q4_0`，推算 25.97 GiB）：

```bash
llama-server \
  -m ./models/qwen4-unsloth/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  -ngl 99 --lazy-mode auto -fa on --jinja \
  -ctk q8_0 -ctv q8_0 -c 65536 -np 1 \
  --mmproj ./models/qwen4-unsloth/mmproj-BF16.gguf \
  -md ./models/qwen4-ggml-sidecar/mtp-Qwen4-35B-A3B-Q4_0.gguf --draft-max 3 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 \
  --host 0.0.0.0 --port 8080 -v
```

24 GB 单卡（RTX 4090 / 3090，`UD-Q4_K_M` + `-ot` 卸后 16 层专家，可按 `llama-fit-params` 收窄到后 8 层 `blk\.3[2-9]`）：

```bash
llama-server \
  -m ./models/qwen4-unsloth/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  -ngl 99 --lazy-mode auto -fa on --jinja \
  -ot "blk\.(2[4-9]|3[0-9])\.ffn_.*_exps\.weight=CPU" \
  -ctk q4_0 -ctv q4_0 -c 32768 -np 1 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 \
  --host 0.0.0.0 --port 8080 -v
```

48 GB 单卡满 1M（`UD-Q6_K` + `mmproj` + `mtp-Q8_0` + `q8_0` KV，推算 44.42 GiB）或 96 GB 单卡满 1M（换 `Q8_0`，推算 52.84 GiB）：

```bash
llama-server \
  -m ./models/qwen4-unsloth/UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf \
  -ngl 99 --lazy-mode auto -fa on --jinja \
  -ctk q8_0 -ctv q8_0 -c 1048576 -np 1 \
  --mmproj ./models/qwen4-unsloth/mmproj-BF16.gguf \
  -md ./models/qwen4-ggml-sidecar/mtp-Qwen4-35B-A3B-Q8_0.gguf --draft-max 3 \
  --host 0.0.0.0 --port 8080 -v
```

Apple Silicon 统一内存（如 64 GB / 128 GB M4 Max，Metal 默认 `-ngl 99`）：同样保持 `--lazy-mode auto`（把 10.73–20.27 GiB PLE 留在内置高速 NVMe，不要加 `--no-mmap`），64 GB 机推荐 `UD-Q4_K_M` 或 `UD-Q6_K` + `q8_0` KV，128 GB 机可直接跑 `Q8_0` + `q8_0` KV。

## 9.2 `-v` 启动日志 7 行必查清单

启动带上 `-v` 后，服务进入监听状态前逐条核对这 7 行：

| 序号 | 日志关键信号 | 合格标准 | 异常含义 |
|---|---|---|---|
| 1 | `general.architecture = qwen4exp` | 正确识别为 `qwen4exp` | 报错说明 llama.cpp 低于 `b12969` / `v1.1.1` |
| 2 | `lazy` / `per_layer_tok_embd` 映射日志 | PLE 张量走独立 lazy mmap，**未**计入 CUDA buffer | 误加了 `--no-mmap` 或显式传了 `--lazy-mode off` |
| 3 | `creating indexer KV cache, size = ... cells` | cell 数与 `-c` 对齐，且类型与 `-ctk` 一致 | 若停在 F16，1M 会多吃 2.34–3.59 GiB |
| 4 | `llama_kv_cache` / `type_k` / `type_v` | 显示 `q8_0` 或 `q4_0` 且 `flash_attn = 1` | 忘了 `-fa on` 导致 KV 量化未生效 |
| 5 | `llama_memory_recurrent` / GDN 循环态 | 单槽约 62.81 MiB；开 `mtp=3` 时约 251.25 MiB | 槽数超预期说明 `-np` 或 `--draft-max` 设大了 |
| 6 | `graph_mtp` / draft model 加载 | 成功加载 `mtp-Qwen4-35B-A3B-*.gguf` | 路径错误，或误拿了 DFlash2 GGUF 喂给 `-md` |
| 7 | `CUDA0 model buffer size` + `KV` + `compute` | 合计低于显卡总显存至少 1 GiB | 过紧时缩小 `-c`、降 `q4_0` KV 或对 24 GB 卡增加 `-ot` 层数 |

## 9.3 7 类高频故障排障速查表

| 故障现象 / 报错 | 根因 | 处置方式 |
|---|---|---|
| `unknown model architecture: 'qwen4exp'` | llama.cpp 版本旧于 `b12969`（2026-12-03） | 升级到 `v1.1.1+` 或最新 `b13171+` 构建 |
| 启动后主机 RAM 或显存暴涨 10–20 GiB 直接 OOM | 命令里加了 `--no-mmap`，触发 `llama-model.cpp` L1887 把 `lazy_mode` 静默切为 `OFF` | 去掉 `--no-mmap`，保持默认 `--lazy-mode auto` |
| 传了 `-ctk q8_0 -ctv q8_0` 但启动报错或显存仍是 F16 大小 | 漏加 `-fa on` | 补上 `-fa on` |
| 24 GB 卡（RTX 4090 / 3090）`UD-Q4_K_M` 加载即 OOM | 固定项 23.10 GiB 超出 23.00 GiB 预算 | 先跑 `llama-fit-params -fitp on`，再配 `-ot "blk\.(2[4-9]\|3[0-9])\.ffn_.*_exps\.weight=CPU"`（或收窄到后 8 层） |
| 单流解码卡顿到 5–15 tok/s 且磁盘灯常亮 | PLE 分片放在机械盘 / NFS 上，或系统无空闲 RAM 留给 page cache | 把 2-shard GGUF 移到本地 NVMe SSD 并确保 ≥ 4 GiB 空闲主机 RAM |
| 用 `-md dflash-Qwen4-35B-A3B-Q8_0.gguf` 启动失败 | DFlash2（PR `#33695`）截至 2026-12-11 仍未合入主干 | 改用 `ggml-org` 的 `mtp-Qwen4-35B-A3B-{Q4_0,Q8_0}.gguf` |
| 思考模式下回答被截断、`content` 为空或思维链混入正文 | 未加 `--jinja` 或请求 `max_tokens` 给太小在 `</think>` 前耗尽 | 启动补 `--jinja`，把 `max_tokens` 调到 ≥ 4096 并同时读取 `reasoning_content` |

> **回到主线**：按“验版本与 NVMe → `plan.py` + `llama-fit-params` 实测 → 核 7 行 `-v` 日志 → 双模式冒烟”四步闭环上线，就能在 24–96 GB 任意单卡上把 Qwen4-35B-A3B 跑稳，同时把尚未合入的 3 个 Open PR 与未实测项留在清晰边界之内。

## 9.4 诚实清单、参考文献与修订记录

### 诚实清单

1. **全章显存堆叠、最长上下文与带宽天花板均为离线推算，未在本机 GPU 上实机压测**：所有权重与 sidecar 字节来自 2026-12-11 Hugging Face `?blobs=true` 真实返回，KV / Indexer / GDN 公式严格核对自 llama.cpp `5303dd9` 源码并由 `common/test_hybrid_ledger.py` 与 `23-qwen4-35b-a3b/test_plan.py` 单元测试锁死；但 `compute=0.5 GiB`、`CUDA ctx=0.5 GiB`、`fit_margin=1.0 GiB` 与每步 ~2.0–3.4 GB 激活字节为推算值，上机务必先用 `llama-fit-params -fitp on` 实测回填。
2. **不编造 `graph_mtp` 加速倍数**：主干 `graph_mtp` 的真实加速比依赖量化精度、卡型带宽和任务分布（代码 vs 对话），本章未虚构任何实测加速数字；仅在第 6.3 节如实转述 Open PR `#33695` 描述中的 DFlash2 初步对照（代码 199 → 428 tok/s、散文 200 → 196 tok/s）并注明未合入主干。
3. **三条 Open PR 随时可能合入改变账本**：一旦 PR `#33912`（FP8 KV）、PR `#33774`（零拷贝主机稀疏 KV）或 PR `#33695`（DFlash2）合入后续版本，llama.cpp 的长上下文体积与投机选型都将改善，届时按新 commit 重新核对即可。

### 参考文献

- [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B) Hugging Face — `Qwen/Qwen4-35B-A3B`（`config.json` @ `c93e56b887`、官方 README、采样参数与长视频建议，2026-12-03）
- [[2]](https://github.com/ggml-org/llama.cpp/pull/33626) llama.cpp PR `#33626` — `model: qwen4`（2026-12-03 18:18Z 合入 `74e7f44650`，最早包含构建 `b12969`）
- [[3]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/models/qwen4exp.cpp) llama.cpp 源码 — `src/models/qwen4exp.cpp`（提交 `5303dd9`，`qwen4exp` 骨干、`build_ple`、`build_qsa_sel` 与 `graph_mtp`）
- [[4]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/llama-memory-hybrid-idx.cpp) llama.cpp 源码 — `src/llama-memory-hybrid-idx.cpp`（`raw|pooled` 并排 QSA Indexer 缓存、增量 `kpool` 维护与 `[TAG_HYBRID_IDX_STATE]` 序列化）
- [[5]](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) Hugging Face — `unsloth/Qwen4-35B-A3B-GGUF`（提交 `3260a77d6f`，2-shard 动态量化主干 + 独立 PLE 分片实测字节）
- [[6]](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) Hugging Face — `ggml-org/Qwen4-35B-A3B-GGUF`（提交 `a13293c9b6`，3-shard 量化与 `mtp-{BF16,Q8_0,Q4_0}` / `mmproj-Q8_0` sidecar 实测字节）
- [[7]](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) llama.cpp Release `v1.1.1`（`b12977`，首个包含 Qwen4 支持的稳定发行版；核对至 `b13171`）
- [[8]](https://github.com/ggml-org/llama.cpp/pull/33912) llama.cpp PR `#33912` — FP8 KV cache（截至 2026-12-11 Open 未合入）
- [[9]](https://github.com/ggml-org/llama.cpp/pull/33774) llama.cpp PR `#33774` — 零拷贝主机稀疏主 KV 卸载（截至 2026-12-11 Open 未合入）
- [[10]](https://github.com/ggml-org/llama.cpp/pull/33695) llama.cpp PR `#33695` — DFlash2 块扩散投机草稿支持（截至 2026-12-11 Open 未合入）
- [[11]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/conversion/qwen4exp.py) llama.cpp 源码 — `conversion/qwen4exp.py`（`LazyChunkedTensor` 流式 PLE、`_SHARED_INPUT_MERGES` 4 组权重合并与 `NEXTN_EH_PROJ` 拼接）
- [[12]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/llama-model.cpp) llama.cpp 源码 — `src/llama-model.cpp`（`LLAMA_LAZY_MODE_AUTO` 4 GiB 阈值与 `!ml.use_mmap` 降级逻辑）
- [[13]](https://unsloth.ai/docs/models/qwen4) Unsloth 文档 — *Run Qwen4-35B-A3B Guide*（Dynamic v3.1 GGUF、Engram SSD 卸载与混搭说明）
- [[14]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/models/templates/Qwen4-35B-A3B.jinja) llama.cpp 模板 — `models/templates/Qwen4-35B-A3B.jinja`（官方 Jinja 聊天与思考模板）
- [[15]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/common/arg.cpp) llama.cpp 源码 — `common/arg.cpp`（`--lazy-mode auto` 命令行解析与默认行为）
- [[16]](https://github.com/vllm-project/recipes/blob/main/models/Qwen/Qwen4-35B-A3B.yaml) vLLM Recipes — `models/Qwen/Qwen4-35B-A3B.yaml`（三引擎 KV 账本横向对照基准）
- [[17]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx) SGLang Cookbook — `Qwen4-35B-A3B.mdx`（三引擎 KV 账本横向对照基准）
- [[18]](22-qwen38-27b.md) 本系列 `LCPP-22` — 《一张卡跑 Qwen3.8-27B》（共享账本预算口径、GDN 循环态与 `-fa on` 量化 KV 前提）

### 修订记录

- **v2.0（2026-12-12）**：对标 `LCPP-22` 全面重构并扩充至 9 章 8 图 18 文献——新增四份 llama.cpp `5303dd9` 核心源码走读（`conversion/qwen4exp.py`、`llama-model.cpp`、`qwen4exp.cpp`、`llama-memory-hybrid-idx.cpp`）、`--no-mmap` 静默关懒加载陷阱、`raw|pooled` 增量重池化原理、32/48/96 GB 8 行逐项堆叠、24 GB 卡 `-ot` 每层 0.455 GiB 精确切层推导、`graph_mtp` 四路 HC 单发矩阵乘源码、MoE 3B 激活四平台理论带宽天花板、`--jinja` 思考/两套采样/长视频口径、`-v` 7 行启动日志清单与 7 类高频排障表。
- **v1.0（2026-12-11）**：首版发布（5 章 4 图），给出主干支持边界、三引擎 KV 对照、两套 GGUF 实测字节与 `plan.py` 基础规划器。
