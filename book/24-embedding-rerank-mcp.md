# LCPP-24｜专题｜Embedding、Rerank 与本地 Tool Calling：单机检索池与 MCP 接入

> **主张（一句话结论）**：在一台 16 至 32 GB 内存或显存的单机上搭起本地知识库与代码助手，靠单个聊天模型往长上下文里硬塞原始文件走不通，必须让 Embedding 向量召回、Reranker 交叉编码精排与支持工具调用的主 LLM 协同常驻。在 llama.cpp 主干提交 `5303dd9`（发行版 `v1.1.1`、滚动构建 `b13171`）上，双向检索模型几乎不占持久 KV 缓存，一对 Q8_0 精度的 bge-m3 与 bge-reranker-v2-m3 连同计算缓冲仅吃约 1.52 GiB，真正决定单机上限和端到端响应速度的是三道工程闸门：其一，检索进程用 `-ub` 与 `-fa on` 控住单批文档长度上限与计算缓冲，防止超长文档被静默截断或二次膨胀；其二，主对话进程用 `--jinja` 与 `--cache-prompt` 把多工具 JSON Schema 编译成惰性 GBNF 语法并复用静态前缀，避免多轮 MCP 工具调用反复重算预填；其三，在 Router 或三进程部署中为三类模型留足常驻预算并隔离 CPU 线程，防止 LRU 频繁换入或线程互抢把端到端耗时拉长两倍以上。
>
> **阅读地图**：导读先给出五条可复核的量化结论；第 1 章界定本地离线 RAG 与代码助手的问题域，拆解三类异构模型共处一台主机时的内存、延迟与调度冲突；第 2 章深入 `src/llama-context.cpp` 与 `tools/server/` 源码，说清 `--embedding` 和 `--reranking` 相对自回归生成的三大内部差异；第 3 章建立 16 至 32 GB 单机三模型共存的内存账本与量化选型标准，并对比 Router 预设与三进程拆分；第 4 章贯通 `--jinja` 模板、GBNF 惰性语法、MCP 协议发现与调用流程，以及多工具 Schema 的首字延迟账；第 5 章实跑 `24-embedding-rerank-mcp/sim_local_mcp.py`，贴出四组真实 stdout 表格分析槽位上限、批尺寸折中与端到端瓶颈转移；第 6 章交付可直接复用的 Router INI 预设、三进程启动脚本、六类高频排障速查表与上线核对清单。
>
> **配套代码**：[24-embedding-rerank-mcp](../24-embedding-rerank-mcp)（含 `sim_local_mcp.py`、`test_local_mcp.py`）；[Colab Notebook](../colab/24-embedding-rerank-mcp.ipynb)。全章模拟数字均在 CPU 上由标准库脚本确定性算得，不含本机 GPU 实测。

---

## 导读：先给结论

1. **三模型共存的内存大头在主模型与 KV 缓存，检索双模型只占零头**：在 16 GB 统一内存（可用 14.5 GiB）上，bge-m3 与 bge-reranker-v2-m3 各选 Q8_0 且配 `-ub 2048 -fa on`，两进程合计仅占 1.52 GiB，余下 7.64 GiB 仍够给 Qwen3-8B Q4_K_M 开出 6 个 16k 的 `q8_0` KV 槽位；把检索模型压到 Q4_K_M 仅省下 0.38 GiB，连多挤出一个聊天槽位都做不到，却会损伤余弦检索召回率。
2. **检索进程没有持久 KV 缓存，计算缓冲随 `-ub` 伸缩**：非因果双向编码器在 llama.cpp 中跳过持久 KV 分配；但关闭 Flash Attention 时，注意力分数矩阵按 $`O(u^2)`$ 膨胀。以 bge-reranker-v2-m3 为例，`-ub 4096` 在 `-fa off` 下计算缓冲飙升至 1,312 MiB，打开 `-fa on` 后压回 304 MiB。
3. **`-ub` 是精排文档的硬截断线，同时决定并发插队尾延迟**：在 `--reranking` 模式下，单篇查询加文档对的长度若超过 `-ub` 会被截断或拒收；24 GB 单卡精排 20 篇 448 token 文档，`-ub` 从 512 提到 2048 让总耗时从 152.2 ms 降到 137.2 ms，但继续拉到 4096 仅快 2 ms，交互式单查插队 P99 等待却从 27.4 ms 涨到 60.5 ms；纯 CPU 上 `-ub 4096` 的吞吐增益不足 0.5%，插队等待却高达 3,967 ms。
4. **多工具 MCP 接入的最大隐性成本在预填上下文，其次才是 GBNF 掩码**：向 `/v1/chat/completions` 注册 40 个紧凑型工具 Schema 会吃掉 6,745 token（占 16k 窗口的 41.2%），冗长型 Schema 更达 10,345 token（占 63.1%）。冷预填首字延迟因此从 250 ms 飙升到 3,075 至 4,575 ms；保持工具列表顺序稳定并开启 `--cache-prompt` 后，热前缀命中把首字延迟压回 267 ms，GBNF 编译加惰性掩码与主机采样开销合计约 109 ms。
5. **端到端瓶颈会随缓存命中与换入策略剧烈转移**：在 24 GB 单卡跑「检索 20 篇、精排 Top-5 加 3 轮 MCP 工具调用与终答」，三模型常驻且前缀缓存命中时总耗时 9.37 s，检索仅占 145 ms（1.5%），主瓶颈在 LLM Decode（74%）；一旦每轮改动工具清单导致前缀缓存失配，预填暴涨至 11.59 s，总耗时翻倍到 18.95 s，主瓶颈立刻转为 LLM Prefill（61%）；若 Router 配成 `models-max = 2` 触发两轮 LRU 换入，冷加载直接多加 4.48 s。

**与系列其他文档的分工**：本章建立在四篇前置章节之上。Roofline 带宽与算力估算见 [LCPP-02｜上手｜推理账本：带宽、算力和启动前算出速度上限](./02-ledger.md)，`ubatch` 与计算图内存规划见 [LCPP-05｜内部｜ggml 与计算图：建图、内存规划、调度和复用](./05-ggml-graph.md)，GBNF、JSON Schema 与 `--jinja` 工具解析见 [LCPP-09｜内部｜采样、语法与聊天模板：截断链、温度、惩罚、GBNF 和模板](./09-sampling-grammar.md)，多模型 Router 预设与 LRU 换出见 [LCPP-16｜内部｜路由与运维：多模型、预设、内存余量和监控](./16-router-ops.md)。本章专注把检索模型、精排模型和本地 MCP 工具链路整合到同一台主机上。

---

## 第 1 章：问题域与单机三模型的资源冲突

本地离线知识库问答与代码库助手面临同一个现实约束：项目源码、设计文档和历史运维记录动辄数百万 token，远超单机主模型能够舒适承载的上下文窗口。即便主模型原生宣称支持 128k 甚至 1M 窗口，在单机上把整个仓库直接塞进一次预填请求依然不可行，原因有三层：第一，数十万 token 的单次预填在消费级显卡或笔记本上耗时数十秒乃至数分钟，互动体验彻底瓦解；第二，超长 KV 缓存会迅速吃干 16 至 32 GB 单机的剩余显存；第三，长上下文里的无关噪声会稀释注意力权重，使模型在多文件代码定位时漏掉关键定义。

### 1.1 单一聊天模型无法兼任召回、精排与工具执行

把本地检索与工具调用拆成三类异构模型协作，是工程上更省内存也更快的解法。每一类模型只承担自己最擅长的计算形态：

- **双塔 Embedding 模型（向量召回）**：把数万个本地文档或代码切片离线编码成固定维度的稠密向量（如 1024 维），存入本地 HNSW 向量索引。用户提问时只需把数十 token 的短查询编码一次，6 ms 内就能从 50k 切片里筛出 Top-20 候选。双塔结构把文档与查询解耦，查询延迟与语料规模近似呈对数关系。
- **交叉编码 Reranker 模型（二阶段精排）**：双塔向量为了速度牺牲了查询词与文档词之间的细粒度交叉注意力，在专有名词、报错栈和精确标识符上常把高相关文档排到第 10 至 20 位。交叉编码器把查询与每篇候选文档拼成一对序列送入同一组 Transformer 层做全连接交互，直接输出标量相关度分数，把 20 篇候选压成最相关的 Top-5 片段（约 1,920 token），送给主模型时既省上下文又提准。
- **主 Chat LLM（推理、规划与本地工具调用）**：只在精排后的小上下文里完成逻辑综合，并通过 OpenAI 兼容的 `tools` 接口发起多轮本地 MCP 工具调用，例如按行读取最新源码、执行只读 SQL 查询或检索本地 git 提交历史，再依据工具返回结果生成最终回答。

![单机本地检索与工具助手依赖三类异构模型](assets/24-embedding-rerank-mcp/fig-01.svg)

### 1.2 三模型共处一台主机时的三类资源冲突

当这三类模型全部落到同一台 16 至 32 GB 内存或显存的主机上，原本各自独立成立的调参直觉会正面相撞：

1. **内存与显存容量冲突**：三个 `llama-server` 进程各自持有权重、计算缓冲与后端运行时上下文（CUDA 每进程约 0.35 GiB，Metal 约 0.15 GiB）。检索模型若按桌面端习惯随手开过大的 `-ub` 且未开 Flash Attention，计算缓冲会悄无声息吞掉超过 1 GiB 显存，挤掉主模型的 KV 并发槽位；若强行在 Router 里用 `models-max = 2` 省显存，每轮 RAG 问答在「召回、精排、生成」之间切换一次，就会触发秒级磁盘重加载。
2. **吞吐与交互延迟冲突**：Embedding 建索引和 Reranker 精排 20 篇候选属于典型的大批预填型负载，吞吐随批尺寸增大而提升；主模型交互对话与单条查询向量化属于低延迟交互型负载。若后台文档重建索引与前台问答共用同一个检索进程，过大的 `-ub` 会让前台单条查询排在长达数百毫秒甚至数秒的批前向后面，形成明显的队头阻塞。
3. **计算线程与内存带宽冲突**：在纯 CPU 或混合卸载主机上，三个 `llama-server` 进程默认都会按逻辑核心数拉满线程池。检索进程正在批量编码文档的同时，主模型也在解码 token，三组满载线程池叠加会产生 3 倍核心数的就绪线程，把三级缓存刷穿并引起频繁的操作系统上下文切换，整体有效带宽腰斩。

解决这三类冲突的前提，是先弄清楚 llama.cpp 在代码层究竟怎样执行 `--embedding` 与 `--reranking`，它和普通自回归对话到底哪里不一样。

---

## 第 2 章：llama.cpp 的检索前向机制与源码锚点

很多第一次用 `llama-server` 跑向量或精排服务的开发者，会下意识沿用聊天模型的参数习惯：给 `-c` 开到 32768，给 `-np` 开到 4，再把 `-ub` 留在默认 512。这套参数在聊天模型上合理，放到 `--embedding` 和 `--reranking` 上却处处拧巴。把 llama.cpp 主干提交 `5303dd9` 的 `src/llama-context.cpp`、`src/llama-graph.cpp` 与 `tools/server/` 对照着拆开，差异一目了然[[1]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/llama-context.cpp)[[2]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/tools/server/server-context.cpp)。

![检索前向无持久 KV 缓存，批上限由 ubatch 决定](assets/24-embedding-rerank-mcp/fig-02.svg)

### 2.1 三大核心结构差异

从模型前向计算图到服务端调度，`--embedding` 和 `--reranking` 与自回归生成存在三处根本分叉：

1. **无持久 KV 缓存与两类架构分水岭**：自回归生成每吐一个 token 都要回看历史全部 K 与 V，因此 `llama_context` 在初始化时会按 `n_ctx` 预先分配整块持久 KV 缓存。双向编码器架构（如基于 XLM-RoBERTa 的 bge-m3 与 bge-reranker-v2-m3，或 BERT、Nomic-BERT 系列）只做整段文本的一次性双向编码，根本不存在逐 token 续写，因此在 `src/llama-context.cpp` 初始化内存管理器时不会分配持久 KV 池，持久 KV 显存占用恒为 0。需要特别区分的是**基于因果解码器改造成的检索模型**（如 Qwen3-Embedding-0.6B 与 Qwen3-Reranker-0.6B）：它们底层沿用 Qwen3 的因果注意力结构，在 llama.cpp 中运行时仍会分配一小块受限于单批长度的临时 KV 缓存，但每次请求汇总完向量或分数后即刻清空，绝不会像多轮聊天那样按 32k 长期占着显存。
2. **注意力掩码形态不同**：自回归对话使用严格下三角因果掩码，位置 $`i`$ 只能看到 $`0 \dots i`$。纯编码器架构的 `--embedding` 与 `--reranking` 在计算图构建时使用**双向非因果掩码**（`LLAMA_ATTENTION_TYPE_NON_CAUSAL`），批内同一序列的全部 token 彼此可见，同时通过序列 ID 隔离掩码确保同一 `ubatch` 里拼装的多条独立文本互不串味。因果检索模型（如 Qwen3-Embedding）则保留因果掩码，因此它必须把全句语义汇总在末尾特殊 token 上，对应 `--pooling last`。
3. **输出层与 `--pooling` 汇总头替代采样链**：自回归模型把最后一个位置（或指定输出位）的隐状态乘以词表大小的 `lm_head` 矩阵，吐出十几万维 logits 交给采样器；`--embedding` 与 `--reranking` 在进入输出投影前或之后直接按 `--pooling` 策略对序列维度做归约，不走任何温度、top-p 或 GBNF 采样链。

### 2.2 `--pooling` 四种模式的物理语义与路由映射

在 `include/llama.h` 与 `src/llama-graph.cpp` 中，llama.cpp 实现了四类面向检索与排序的汇总模式，必须与模型训练时的池化头严格对应[[3]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/llama-graph.cpp)：

| `--pooling` 取值 | 数学操作 | 典型适配模型 | 服务端对应路由 |
|---|---|---|---|
| `cls` | 取序列第 0 位特殊标记 `[CLS]` 或 `<s>` 的隐状态并做 L2 归一化 | bge-m3、bge-large-zh、mxbai-embed | `/v1/embeddings` |
| `mean` | 对同一序列内所有有效 token 的隐状态按长度求均值并归一化 | nomic-embed-text、e5-large、gte-multilingual | `/v1/embeddings` |
| `last` | 取序列最后一个有效 token（通常为 EOS）的隐状态并归一化 | Qwen3-Embedding-0.6B、Qwen3-Embedding-4B、NV-Embed | `/v1/embeddings` |
| `rank` | 取分类头输出维度（单标量或双类差值 logit）作为查询与文档相关度分 | bge-reranker-v2-m3、jina-reranker-v2、Qwen3-Reranker | `/v1/rerank`、`/reranking` |

当 GGUF 元数据里已写入 `pooling_type` 键时，`llama-server` 在不传 `--pooling` 的情况下会读取模型默认配置；但早期社区转换的 GGUF 或手工微调导出的文件常缺失该键，此时服务端会回落到默认策略。若模型训练时用 `cls` 而推理时误用了 `mean`，服务端仍会正常返回 1024 维浮点数组且不报任何 HTTP 错误，但召回排序的余弦分布会整体坍塌，属于典型的静默退化。

### 2.3 `-ub`、`-b` 与 `-np` 在检索服务中的真实职责

阅读 `tools/server/server-task.cpp` 与 `tools/server/server-context.cpp` 处理 `SERVER_TASK_TYPE_EMBEDDING` 和 `SERVER_TASK_TYPE_RERANK` 的代码路径，能彻底理清三个最容易配错的参数[[2]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/tools/server/server-context.cpp)[[4]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/tools/server/server-task.cpp)：

- **`-ub`（物理微批 `n_ubatch`）决定单次前向的物理上限与吞吐**：双向编码器无法像因果预填那样把一条长文本拆成多个 `ubatch` 分块累加到 KV 缓存里再拼接注意力，一条完整的序列必须在**同一个 `ubatch`** 内完成整段双向注意力计算。因此对于 `--embedding` 与 `--reranking`，`-ub` 既是单次前向能塞进多少条短文本并排计算的吞吐旋钮，也是**单条输入（或查询加单篇文档拼接对）允许的最大 token 硬上限**。
- **`-b`（逻辑批 `n_batch`）决定单次调度能装入的逻辑总 token 池**：服务端收到一次包含 20 篇文档的 `/v1/rerank` 请求时，会先把 20 组 `(query, doc)` 文本按模型的分隔符模板拼成 20 条子任务，再按 `n_ubatch` 贪心打包成若干物理微批依次送入 `llama_decode`（或编码器 `llama_encode`）。通常建议在检索进程上把 `-b` 与 `-ub` 设为相等，或者让 `-b` 为 `-ub` 的整数倍（如 `-b 4096 -ub 2048`），避免逻辑批小于物理微批造成算力浪费。
- **`-np`（并发槽位数 `n_parallel`）不再成倍放大 KV 显存**：在聊天服务中，`-np 4` 意味着总 `-c` 要拆给 4 个长上下文槽位，或者把 KV 池扩大 4 倍（见 LCPP-14）。在双向检索服务中，槽位只承担 HTTP 任务排队、结果收集与响应封装，不带来额外的持久 KV 分配；但过高的 `-np` 会让大量长文档并发挤占同一个进程的事件循环，实战中检索进程设为 `-np 2` 至 `-np 4` 即可，吞吐主要由 `-ub` 决定。

> **本章小结**：`--embedding` 与 `--reranking` 在 llama.cpp 里走的是无持久 KV 的一次性前向加 `--pooling` 汇总路径。调聊天服务看 `-c` 与 `-np`，调检索服务看 `--pooling`、`-ub` 与 `-fa on`；弄清这组映射，后面的内存账本与批尺寸取舍才不会算偏。

---

## 第 3 章：单机三模型共存的内存账本与延迟预算

把 Embedding、Reranker 与主对话模型装进一台 16 至 32 GB 的单机之前，必须先拉出一本按字节闭合的内存与显存总账。单机容量不像集群可以随时水平扩容，差 0.5 GiB 就可能从全上卡流畅运行跌落到静默换出或启动直接 OOM。

### 3.1 单机三模型共存的五项闭合公式

在一台可用内存或显存预算为 $`M_{\text{usable}}`$ 的主机上（扣除操作系统、桌面合成器与安全余量约 1.5 至 2.0 GiB），三个常驻模型的总占用由五部分相加得到：

$$
M_{\text{total}} = M_{\text{emb}} + M_{\text{rr}} + W_{\text{chat}} + M_{\text{comp,chat}} + M_{\text{rt}} + N_{\text{slot}} \cdot C_{\text{slot}} \cdot b_{\text{kv}}
$$

逐项拆解每个符号的物理来源：

1. **检索进程内存 $`M_{\text{emb}}`$ 与 $`M_{\text{rr}}`$**：每个检索进程等于权重体积 $`W`$、计算缓冲 $`M_{\text{comp}}(u, \text{FA})`$ 与（仅对因果编码器非零的）单批临时 KV $`u \cdot b_{\text{kv,enc}}`$ 之和。其中计算缓冲由基础工作区、F32 激活中间张量与注意力分数矩阵构成：

$$
M_{\text{comp}}(u, \text{FA}) \approx M_{\text{base}} + \frac{4 u (4 d_{\text{model}} + 3 d_{\text{ff}})}{2^{20}} + \begin{cases} \dfrac{4 H_q u \cdot 64}{2^{20}}, & \text{FA = on} \\[8pt] \dfrac{4 H_q u^2}{2^{20}}, & \text{FA = off} \end{cases} \quad (\text{MiB})
$$

以 bge-m3 与 bge-reranker-v2-m3（24 层、$`d_{\text{model}} = 1024`$、$`d_{\text{ff}} = 4096`$、$`H_q = 16`$）为例：当 `-ub 2048` 且开启 `-fa on` 时，计算缓冲仅 168 MiB（0.164 GiB）；一旦漏开 `-fa on`，注意力矩阵一项就多吃 $`4 \times 16 \times 2048^2 = 256\text{ MiB}`$，总缓冲涨到 416 MiB；若把 `-ub` 拉到 4096 且关闭 Flash Attention，单注意力矩阵就要吃掉 1,024 MiB，总缓冲飙至 1,312 MiB（1.28 GiB），比模型权重本身还胖两倍。

2. **主对话模型固定项 $`W_{\text{chat}} + M_{\text{comp,chat}}`$**：稠密主模型的 GGUF 权重加上按 `-ub 512` 估算的计算缓冲（Qwen3-8B Q4_K_M 权重 4.68 GiB，固定项 4.88 GiB；Qwen3-14B Q4_K_M 权重 8.39 GiB，固定项 8.63 GiB；Qwen3-32B Q4_K_M 权重 18.42 GiB，固定项 18.71 GiB）。
3. **进程运行时上下文 $`M_{\text{rt}}`$**：每个独立 `llama-server` 进程在 CUDA 上会额外消耗约 0.35 GiB 的驱动上下文与 cuBLAS 工作区，在 Apple Metal 统一内存上约 0.15 GiB，在纯 CPU 上约 0.08 GiB。三进程常驻在 CUDA 上共付约 1.05 GiB；若走 `llama-server` Router 模式（见 LCPP-16），主路由进程本身仅增约 0.04 GiB，但它依然为每个已加载模型派生独立子进程，因此三模型全常驻时运行时开销为 1.09 GiB。
4. **主模型持久 KV 池 $`N_{\text{slot}} \cdot C_{\text{slot}} \cdot b_{\text{kv}}`$**：单 token 的 KV 字节数由 GQA 头型和量化类型决定：

$$
b_{\text{kv}} = 2 \cdot L \cdot H_{\text{kv}} \cdot d_{\text{head}} \cdot s_{\text{type}}
$$

其中 $`s_{\text{f16}} = 2`$ 字节，$`s_{\text{q8\_0}} = 34 / 32 = 1.0625`$ 字节，$`s_{\text{q4\_0}} = 18 / 32 = 0.5625`$ 字节。代入三款常见主模型：Qwen3-8B（36 层、8 KV 头、128 维）在 `q8_0` 下为 76.5 KiB/tok，16k 单槽仅 1.20 GiB；Qwen3-14B（40 层）为 85.0 KiB/tok，32k 单槽为 2.66 GiB；Qwen3-32B（64 层）为 136.0 KiB/tok，16k 单槽在 `q8_0` 下为 2.12 GiB，而在未量化 F16 下高达 4.00 GiB。

![三模型共存时检索仅占约 1.5 GiB，主模型与 KV 决定上限](assets/24-embedding-rerank-mcp/fig-03.svg)

### 3.2 检索模型优先 Q8_0 与 F16 的量化依据

在主对话模型上，Q4_K_M 往往是单机容量与质量的甜点；但在 0.5B 至 0.6B 量级的 Embedding 与 Reranker 模型上，盲目压缩到 Q4_K_M 是一笔极不划算的买卖。原因有两条，一条看质量，一条看账本：

- **质量敏感度差异**：向量检索和交叉精排直接依赖隐藏层表征的细粒度余弦排序与分类头 logits 差值。小参数模型本就缺乏大模型的冗余通道，4-bit 非对称量化叠加短序列归一化后，容易把原本排在第 3 和第 8 位的相近技术文档顺序颠倒，进而让主模型拿到错误证据。Q8_0 每 32 个权重仅配一个 F16 缩放因子，量化误差比 Q4_K_M 低一个数量级，与 F16 检索召回率几乎持平。
- **内存收益极微**：bge-m3 与 bge-reranker-v2-m3 单模型在 Q8_0 下仅 0.60 GiB，压到 Q4_K_M 降为 0.41 GiB，两个模型加起来一共只省出 **0.38 GiB**。在 16 GB 机器上，这 0.38 GiB 连多开一个 Qwen3-8B 的 16k 槽位（1.20 GiB）都不够，并发槽位上限仍卡在 6 个；而在 24 GB 与 32 GB 机器上，380 MiB 更是微不足道。因此单机共存的通用选型策略十分明确：16 GB 与 24 GB 机器给检索双模型选 **Q8_0**，32 GB 机器余量宽裕时可直接上 **F16**（两模型合计仅比 Q8_0 多 0.96 GiB）。

### 3.3 Router 预设与三进程端口拆分的架构取舍

托管三个模型时，llama.cpp 社区有两条成熟路径，二者的物理内存账几乎相同，差别在运维治理与防抖动策略：

| 对比维度 | `llama-server` Router 预设（关联 LCPP-16） | 三进程独立端口拆分（`:8081`、`:8082`、`:8080`） |
|---|---|---|
| 接入入口 | 单一端口 `:8080`，按请求体 `model` 字段转发到子进程 | 三个独立端口，由客户端或本地反向代理按路径分流 |
| 内存与运行时开销 | 每常驻模型一个子进程，加约 0.04 GiB 主进程 | 三个独立进程，无主路由进程 |
| 进程隔离与限核 | 通过 INI 段内各自的 `threads` 与 `ubatch-size` 独立配置 | 可直接在 systemd 或 shell 层套 `taskset` 或 `numactl` 硬绑核 |
| 致命误配风险 | 忘了设 `models-max = 3` 与 `load-on-startup = true`，触发 LRU 反复换出 | 三个进程均未设 `-t`，CPU 上互相抢核拖慢两倍 |
| 适用场景 | 希望统一 API 入口、集中热重载预设的本地开发机 | 需要严格操作系统级绑核、检索与生成分开监控的常驻工作站 |

无论选择哪一种拓扑，只要单机总内存够放下三模型常驻，就必须保证三个工作进程全部常驻内存。把 `models-max` 设为 2 去省 0.76 GiB 的检索显存，会在每次用户提问时被迫卸载并重新加载主模型或精排模型，把原本 145 ms 的检索链路拖成 4.5 秒以上的冷启动停顿。

### 3.4 端到端检索延迟的 Roofline 拆解

单次检索阶段（向量化查询、本地 ANN 粗排、交叉编码精排 $`K`$ 篇候选）的总耗时由三段组成：

$$
T_{\text{retrieval}} = t_{\text{fwd}}(\text{emb}, L_q) + t_{\text{ann}}(N_{\text{corpus}}) + \sum_{j=1}^{\lceil K / m \rceil} t_{\text{fwd}}(\text{rr}, B_j)
$$

其中每次前向 $`t_{\text{fwd}}`$ 服从 LCPP-02 的 Roofline 模型，取权重带宽时间与矩阵算力时间之大者再加单次调度启动开销 $`t_{\text{launch}}`$：

$$
t_{\text{fwd}}(B) = \max\left(\frac{W_{\text{bytes}}}{\text{BW}_{\text{eff}}}, \frac{2 P B + 4 L d_{\text{model}} \sum_i s_i^2}{\text{FLOPS}_{\text{eff}}}\right) + t_{\text{launch}}
$$

从公式能直接看出单批大小 $`m = \lfloor u / (L_q + L_d) \rfloor`$ 的作用机制：增大 `-ub` 会减少前向批数 $`\lceil K / m \rceil`$，摊薄权重读取与核函数发射开销；但当单批 token 数超过硬件拐点（24 GB GPU 拐点约 107 token，CPU 拐点更低至 27 token）进入算力受限区后，继续放大 `-ub` 几乎不再缩短总耗时，反而按比例拉长单个微批的独占执行时间，恶化并发请求的插队等待。

---

## 第 4 章：本地 Tool Calling、GBNF 语法约束与 MCP 接入

有了精排后的 Top-5 文档，本地助手已经能回答静态知识库问题；但遇到「查一下当前分支最近三次提交改了哪些函数」或「执行只读 SQL 核对最新指标」这类动态任务时，主模型必须通过标准工具协议调用外部能力。把 llama.cpp 原生的 `--jinja` 工具调用机制与 Model Context Protocol（MCP）接在一起，就能在完全离线的单机上跑通零幻觉的本地工具执行链路[[5]](https://modelcontextprotocol.io/specification/2025-06-18)[[6]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/docs/function-calling.md)。

### 4.1 `--jinja`、`common/chat.cpp` 与 GBNF 惰性语法链路

LCPP-09 已经拆解过 `common/chat.cpp` 与 `common/json-schema-to-grammar.cpp` 的基础原理。把它们放到本地工具调用的完整请求路径里，一次带 `tools` 字段的 `POST /v1/chat/completions` 请求在 `llama-server` 内部会依次经过五个步骤[[6]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/docs/function-calling.md)[[7]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/common/chat.cpp)：

1. **格式探测与模板渲染**：启动参数带上 `--jinja` 后，`server` 读取 GGUF 元数据里的 `tokenizer.chat_template`，由内置 `minja` 引擎将 `messages` 与 `tools` 数组渲染成模型原生训练时见过的提示词文本（例如 Qwen3 系列的 `<tools>...</tools>` 声明与 `<tool_call>` 调用约定），并自动识别出该模型对应的解析器家族（`COMMON_CHAT_FORMAT_HERMES_2_PRO`、`QWEN3_CODER`、`LLAMA_3_X` 等）。
2. **JSON Schema 到 GBNF 的实时编译**：`common/chat.cpp` 将 OpenAI `tools` 列表里的每个函数名与 `parameters` JSON Schema 汇总成一份联合 Schema，调用 `json_schema_to_grammar()` 编译成等价的 GBNF 语法规则。规则只允许模型产出注册表里真实存在的工具名、合法参数键与符合类型枚举的值，从采样层彻底杜绝编造工具名、漏写必填字段或吐出残缺 JSON 括号的格式幻觉。
3. **触发词驱动的惰性语法（Lazy Grammar）**：正如 LCPP-09 所述，强制全文套用 JSON 语法会剥夺模型先思考、再决定是否调工具的自由，甚至损伤推理准确率。因此 llama.cpp 为 `tool_choice: "auto"` 构造的是**惰性语法**：在模型输出普通正文或 `<think>...</think>` 思考链期间，语法采样器处于休眠状态，掩码开销为 0；只有当采样出的 token 序列命中触发标记（例如 `<tool_call>` 与 `preserved_tokens` 保护的特殊标记）时，GBNF 约束才瞬间激活，把随后几十个 token 锁死在合法工具调用 JSON 内，直到闭合标签出现再解除约束。
4. **结构化解析回填 `tool_calls`**：生成结束后，`common_chat_parse()` 按同一家族的解析规则把输出流拆分为 `reasoning_content`（思考段）、`content`（面向用户的自然语言）与 `tool_calls` 数组（含 `id`、`function.name` 与已校验的 `arguments` JSON 字符串），组装成标准 OpenAI 响应返回给调用方。
5. **不可忽视的联动副作用**：只要请求携带了活跃语法约束，`common/sampling.cpp` 会自动关闭实验性的 `--backend-sampling`，退回主机端拷贝 logits 并由 CPU 执行采样链。每生成 1 个 token 约增加 0.18 ms 的主机采样代价，在 320 token 的多轮总输出里约占 57.6 ms，远小于预填与解码，但仍需计入总账。

### 4.2 MCP Client、MCP Server 与 `llama-server` 的协同流程

MCP 解决的是「工具定义与执行如何与模型引擎解耦」的问题。需要注意职责边界：`llama-server` 本身是纯粹的推理引擎，它只讲 OpenAI 兼容的 `/v1/chat/completions` 协议，并不直接连接 MCP Server；真正充当粘合剂的是运行在同一台机器上的 **MCP Client**（例如本地 IDE 插件、命令行 Agent 或几十行 Python 编排脚本）[[5]](https://modelcontextprotocol.io/specification/2025-06-18)。

![Jinja 模板与惰性 GBNF 串起本地 MCP 工具调用](assets/24-embedding-rerank-mcp/fig-04.svg)

整条本地调用链路由两类传输协议支撑：

- **本地子进程 `stdio` 传输**：适合本机文件系统、Git 仓库、SQLite 只读查询、代码 AST 检索等零网络依赖的本地工具。MCP Client 直接拉起 MCP Server 子进程，经标准输入输出交换 JSON-RPC 2.0 报文，往返延迟低至亚毫秒级，且天然不暴露本地监听端口。
- **Streamable HTTP 传输**：适合常驻后台、需要维护数据库连接池或共享索引状态的本地工具服务（监听回环地址 127.0.0.1）。一条 HTTP 端点同时承接 `tools/list`、`tools/call` 请求与流式进度回报。

完整执行流分两个阶段循环推进：第一阶段，MCP Client 启动时向所有已配置的 MCP Server 发送 `tools/list`，收集各工具的 `name`、`description` 与 `inputSchema`，直接映射成 OpenAI 的 `tools` 数组；收到用户提问后，先调本地 `:8081` Embedding 与 `:8082` Reranker 拿到 Top-5 语料，连同 `tools` 数组一并 POST 给 `:8080` `llama-server`。第二阶段，收到带 `tool_calls` 的响应后，MCP Client 按工具名路由到对应 MCP Server 发出 `tools/call`，拿到真实执行结果后包装为 `role: "tool"` 消息追加到对话历史末尾，再次发往 `llama-server`，直到模型不再请求工具并输出最终答案。

### 4.3 多工具 Schema 的 Token 预算、前缀缓存与首字延迟代价

接入 MCP 之后，开发者最容易踩进一个隐蔽的性能陷阱：**一口气把 filesystem、git、sqlite、browser、shell 等五六个 MCP Server 里的三四十个工具全部注册进每次请求**。这些工具的 JSON Schema 在发送给 `llama-server` 时并不是免费的元数据，Jinja 模板会原封不动把每个工具的名称、描述、参数类型、枚举和示例全部拼进系统提示词，算进真实预填 token 数。

用经验线性模型可以快速估算出这笔上下文预算：基础 ChatML 工具指令模板占约 145 token；每个紧凑型工具定义（平均 5 个参数，简短描述）占约 $`55 + 22 \times 5 = 165`$ token；若开发者照搬带长段示例、嵌套说明的冗长型 Schema，每个工具会膨胀到 $`85 + 34 \times 5 = 255`$ token：

$$
N_{\text{tools\_tok}} \approx 145 + n_{\text{tools}} \cdot \left(c_0 + c_1 \cdot \bar{p}\right)
$$

当工具数达到 40 个时，紧凑型 Schema 已经吃掉 6,745 token（占 16k 窗口的 41.2%），冗长型 Schema 更是吃掉 **10,345 token（占 16k 窗口的 63.1%）**。用户还没输入一个字，大半上下文已经被工具说明书占满。

![前缀缓存把 40 个 MCP 工具的首字延迟压回 267 毫秒](assets/24-embedding-rerank-mcp/fig-05.svg)

更直接的交互延迟冲击落在首字延迟（TTFT）上。按 2,400 tok/s 的预填速度计算，冷预填 40 个紧凑工具加 600 token 用户输入需要 3,075 ms，冗长型更是拖到 4,575 ms。稳住多轮 MCP 响应速度的核心杠杆，是 LCPP-14 讲过的 **`--cache-prompt` 前缀缓存**配合严格的**前缀不变性规范**：

- **把静态内容永远置顶**：系统指令与全部 MCP 工具定义固定排在消息列表最前面，且工具数组必须按工具名稳定排序（不要把每次请求动态变化的当前时间戳或随机会话 ID 写进 system 提示词，更不要按字典遍历的随机顺序序列化 `tools`）。
- **把动态检索语料放在工具定义之后**：RAG 精排出的 Top-5 文档随每次提问而变，务必放在用户消息或工具声明之后，保证「系统提示词加全部 MCP 工具」这段前缀跨请求、跨轮次 100% 字节一致。
- **按需动态路由工具子集**：当本地 MCP 工具总数超过 15 至 20 个时，可先用常驻的 `:8081` Embedding 进程对工具描述做一次 5 ms 的向量预筛，只把最相关的 5 至 8 个工具放进当前会话的 `tools` 列表，既省上下文又减少主模型选错工具的概率。

---

## 第 5 章：离线 CPU 模拟器实算与瓶颈转移

为了把前三章的公式落成可复核、可回归验证的具体数字，本章配套编写了零第三方依赖的离线模拟器 `24-embedding-rerank-mcp/sim_local_mcp.py`（附 18 个单元测试 `test_local_mcp.py`）。以下全部数据均在 CPU 上运行 `python3 sim_local_mcp.py --scenario all` 实得，直接贴入真实 stdout 并逐项解读工程含义。

### 5.1 场景一：16 / 24 / 32 GB 单机三模型内存分账与槽位上限

运行 `python3 24-embedding-rerank-mcp/sim_local_mcp.py --scenario mem`，输出如下：

```text
=== 场景 1：16 / 24 / 32 GB 单机三模型共存内存账本与槽位上限 ===
方案                                可用   Emb    RR   Chat   RT   余量KV   槽ctx   单槽KV   槽数     单槽上限
-----------------------------------------------------------------------------------------------
16G-Q8检索+8B-Q4 (3proc)          14.5  0.76  0.76   4.88 0.45   7.64  16384   1.20    6    40960
16G-F16检索+8B-Q4 (3proc)         14.5  1.24  1.24   4.88 0.45   6.68  16384   1.20    5    40960
16G-Q4检索+8B-Q4 (对照)             14.5  0.57  0.57   4.88 0.45   8.02  16384   1.20    6    40960
24G-Q8检索+14B-Q4 (Router常驻)      22.5  0.76  0.76   8.63 1.09  11.25  32768   2.66    4    40960
24G-Qwen3检索+14B-Q4 (因果池)        22.5  0.97  0.97   8.63 1.09  10.84  32768   2.66    4    40960
24G-Q8检索+32B-Q4 (16k越线)         22.5  0.76  0.76  18.71 1.09   1.17  16384   2.12    0     8192
32G-F16检索+32B-Q4 (q8 KV)        30.5  1.24  1.24  18.71 1.09   8.21  16384   2.12    3    40960
32G-F16检索+32B-Q4 (f16 KV)       30.5  1.24  1.24  18.71 1.09   8.21  16384   4.00    2    32768
32G-Q8检索+14B-Q6 (高并发)           30.5  0.76  0.76  11.51 1.09  16.37  32768   2.66    6    40960
```

从九组对照里可以直接读出四条硬结论：

1. **16 GB 档位（14.5 GiB 可用）**：Qwen3-8B Q4_K_M 配 Q8_0 检索双模型（bge-m3 与 bge-reranker-v2-m3 各占 0.76 GiB），剩余 7.64 GiB 足够开出 **6 个 16k 槽位**；换成 Q4_K_M 检索后余量只增加 0.38 GiB，槽位数依然是 6 个，毫无并发收益；换成 F16 检索则多吃 0.96 GiB，槽位数掉到 5 个。因此 16 GB 机器锁定 **Q8_0 检索配 8B 主模型**。
2. **24 GB 档位（22.5 GiB 可用）**：Qwen3-14B Q4_K_M 配 Q8_0 检索双模型与 Router 三常驻（运行时 1.09 GiB），剩余 11.25 GiB 可开 **4 个 32k 槽位**；即使把检索双模型换成因果架构的 Qwen3-Embedding-0.6B 与 Qwen3-Reranker-0.6B，每进程因单批 2048 token 临时 KV 多占 0.21 GiB，余量仍有 10.84 GiB，依然稳稳放进 4 个 32k 槽位。反观试图在 24 GB 单卡硬塞 Qwen3-32B Q4_K_M（18.71 GiB）加三常驻检索时，KV 余量只剩 1.17 GiB，连 1 个 16k 槽位（2.12 GiB）都放不下，单槽上下文被迫砍到 8,192 token，根本装不下带多工具 Schema 与 RAG 语料的 3 轮对话。
3. **32 GB 档位（30.5 GiB 可用）**：这才真正迈过 32B 三模型共存门槛。Qwen3-32B Q4_K_M 配 F16 检索双模型，在 `q8_0` KV 下可开 **3 个 16k 槽位**（单槽直达 40,960 原生上限）；若忘开 `-ctk q8_0 -ctv q8_0` 停在 F16 KV，单槽 KV 暴涨到 4.00 GiB，并发槽位从 3 掉到 2，单槽上限也跌回 32,768。如果业务更看重多路代码助手并发，选 Qwen3-14B Q6_K 配 Q8_0 检索可同时托起 **6 个 32k 槽位**。

### 5.2 场景二：`-ub` 尺寸对精排吞吐、计算缓冲与插队延迟的影响

运行 `python3 24-embedding-rerank-mcp/sim_local_mcp.py --scenario batch`，扫描 bge-reranker-v2-m3（Q8_0）精排 20 篇查询加文档对（每对 448 token，合计 8,960 token）在五档 `-ub` 下的表现：

```text
=== 场景 2：ubatch (-ub) 对 bge-reranker-v2-m3 (Q8_0) 精排 20 篇×448 tok 的吞吐与排队影响 ===
-- 硬件：24 GB 单卡 (RTX 4090/3090 级) --
   -ub    截断?   篇/批   批数     总耗时ms    吞吐tok/s   FA开MiB   FA关MiB    插队P99ms
--------------------------------------------------------------------------
   256    YES     1   20      94.3      54286     49.0     52.0        4.7
   512     no     1   20     152.2      58884     66.0     80.0        7.6
  1024     no     2   10     142.2      63026    100.0    160.0       14.2
  2048     no     4    5     137.2      65323    168.0    416.0       27.4
  4096     no     9    3     135.2      66290    304.0   1312.0       60.5

-- 硬件：16 GB 纯 CPU (8 核 DDR5) --
   -ub    截断?   篇/批   批数     总耗时ms    吞吐tok/s   FA开MiB   FA关MiB    插队P99ms
--------------------------------------------------------------------------
   256    YES     1   20    5004.3       1023     49.0     52.0      250.2
   512     no     1   20    8861.0       1011     66.0     80.0      443.0
  1024     no     2   10    8836.0       1014    100.0    160.0      883.6
  2048     no     4    5    8823.5       1015    168.0    416.0     1764.7
  4096     no     9    3    8818.5       1016    304.0   1312.0     3967.4
```

这张扫描表把 `-ub` 的三重约束全部摊在了台面上：

- **256 行的低耗时来自截断假象**：文档对长 448 token，`-ub 256` 触发截断（`YES`），只算了每篇的前半段，后半段关键证据全丢，因此总耗时表面降到 94.3 ms，线上召回准确率会直接崩掉。生产配置的第一条底线是 **`-ub` 必须严格大于业务最长查询加文档对的 token 数**。
- **GPU 上的甜点落在 `-ub 2048` 配 `-fa on`**：在 24 GB 单卡上，`-ub` 从 512 提到 2048，前向批数从 20 批降到 5 批，吞吐从 58.9k 涨到 65.3k tok/s，总耗时降到 137.2 ms，交互插队 P99 等待仅 27.4 ms；继续翻倍到 4096，总耗时只再抠出 2.0 ms（1.5%），插队 P99 等待却翻倍到 60.5 ms，如果忘开 `-fa on`，计算缓冲更从 416 MiB 飙升到 **1,312 MiB**。
- **纯 CPU 上切忌盲目拉大 `-ub`**：在 8 核 DDR5 CPU 上，单篇 448 token 早就越过 CPU 的 Roofline 拐点进入纯算力受限区。`-ub` 从 512 拉到 4096，20 篇总耗时仅从 8,861 ms 微降至 8,818 ms（提速不足 0.5%），但单批独占耗时却从 443 ms 暴涨到 **3,967 ms**，任何前台交互请求只要撞上后台精排批次，就会白等近 4 秒。纯 CPU 检索进程把 `-ub` 紧贴最长文档上限（如 512 或 1024）远比盲目设 4096 合理。

### 5.3 场景三：多工具 MCP Schema 的 Token 预算与 GBNF 开销

运行 `python3 24-embedding-rerank-mcp/sim_local_mcp.py --scenario mcp`，量化工具数量从 0 增长到 40 时的上下文侵蚀与延迟账：

```text
=== 场景 3：MCP 多工具 JSON Schema 注入的 Token 预算、TTFT 与 GBNF 代价 (16k 上下文, 2400 tok/s prefill) ===
   工具数 Schema风格    工具Tok   占16k%   冷TTFTms   热TTFTms   GBNF编译ms     掩码+采样ms
---------------------------------------------------------------------------
     0 compact         0    0.0%     250.0     252.0       0.00         0.0
     1 compact       310    1.9%     380.3     253.2       1.15        63.6
     5 compact       970    5.9%     656.7     254.6       2.55        66.7
    12 compact      2125   13.0%    1140.4     257.0       5.00        72.2
    20 compact      3445   21.0%    1693.2     259.8       7.80        78.4
    40 compact      6745   41.2%    3075.2     266.8      14.80        94.0
    20 verbose      5245   32.0%    2443.2     259.8       7.80        78.4
    40 verbose     10345   63.1%    4575.2     266.8      14.80        94.0
```

对比最后两列与冷热 TTFT，可以纠偏一个常见误解：很多开发者担心 GBNF 语法约束太慢而不敢开严格工具 Schema，实际算下来 40 个工具的 GBNF 编译仅 14.8 ms，整轮 320 输出 token 的惰性掩码加主机采样代价也才 94.0 ms；真正吃掉 3 至 4.5 秒的元凶是冷预填那几千上万个工具定义 token。把工具 Schema 精简为紧凑风格、并用前缀缓存锁住静态头部，就能同时保住零格式幻觉和 267 ms 级的首字响应。

### 5.4 场景四：端到端 RAG 加 3 轮 MCP 工具调用延迟拆解与瓶颈转移

运行 `python3 24-embedding-rerank-mcp/sim_local_mcp.py --scenario e2e`，完整模拟一次「查询向量化、HNSW 召回 20 篇、精排 Top-5、注册 12 个 MCP 工具执行 3 轮工具调用加 280 token 终答」的六组环境对照：

```text
=== 场景 4：端到端「检索 20 篇 -> 精排 Top-5 -> 3 轮 MCP 工具调用 -> 终答」延迟拆解 ===
配置                            检索ms  Prefill   Decode   GBNF  MCP-IO    LRU换入     总耗时ms 主瓶颈
--------------------------------------------------------------------------------------------------------
24G-GPU 三常驻+缓存开                145     2011     6958    144     114        0      9372 LLM Decode (74%)
24G-GPU 三常驻+缓存失配               145    11592     6958    144     114        0     18953 LLM Prefill (61%)
24G-GPU Router LRU(2换)         145     2011     6958    144     114     4483     13856 LLM Decode (50%)
16G-统一内存 三常驻+缓存开               903     7417    16172    144     114        0     24750 LLM Decode (65%)
16G-CPU 绑核隔离(8B)              8893    74115    64686    144     114        0    147953 LLM Prefill (50%)
16G-CPU 3进程抢核(2.2x)          19546   163046   142310    144     114        0    325161 LLM Prefill (50%)
```

![前缀失配与 LRU 换入把端到端耗时放大一倍](assets/24-embedding-rerank-mcp/fig-06.svg)

六行数字清晰勾勒出本地 RAG 加 MCP 系统的四次瓶颈转移规律：

1. **健康基线（24 GB 单卡三常驻且缓存命中，9.37 s）**：检索全部三步（向量化、HNSW、20 篇精排）加起来只有 **145 ms（占比 1.5%）**，GBNF 约束与本地 MCP 工具 IO 分别只占 144 ms 与 114 ms；真正决定用户等待的是 3 轮工具参数加终答共 475 token 的 LLM Decode（6.96 s，占比 74%）。在健康状态下，优化重点应放在主模型量化与投机解码（LCPP-13），折腾检索速度收益极小。
2. **第一次瓶颈转移：前缀缓存失配（9.37 s 飙升至 18.95 s）**：只要 MCP Client 在每轮请求里改了系统提示词（如注入实时秒级时间）或重排了 `tools` 数组顺序，四次请求的提示词前缀全部失效，总预填 token 从 3,529 暴涨到 20,406，LLM Prefill 从 2.01 s 飙至 **11.59 s（占比 61%）**，一举反超 Decode 成为第一瓶颈，端到端耗时直接翻倍。
3. **第二次瓶颈转移：Router `models-max = 2` 引发 LRU 换入（9.37 s 涨至 13.86 s）**：即使前缀缓存命中，两次冷加载换入也白白烧掉 **4.48 s**；若多轮工具调用期间再次触发知识库补检，换入次数翻倍后 LRU 延迟将压过所有推理阶段。
4. **第三次瓶颈转移：纯 CPU 部署与线程互抢（148 s 恶化至 325 s）**：在无 GPU 的 8 核 CPU 主机上，单次精排 20 篇就需 8.89 s，多轮预填与解码合计近 148 s，交互式多轮 Agent 体验已经捉襟见肘；如果三个进程还不做 `-t` 线程隔离，三组满核线程池互相抢占导致 2.2 倍带宽与调度退化，整条链路会拖到 325 s（超过 5 分钟）。纯 CPU 单机只适合离线建库加单轮轻问答，且必须严格隔离线程。

---

## 第 6 章：启动脚本模板、排障清单与上线核对

把前面算清的账本、参数与避坑规则收束成可直接落盘执行的配置模板、高频故障速查表和上线前核对项。所有示例均基于 llama.cpp `5303dd9`（`v1.1.1` / `b13171`）口径，部署前先将模型路径与 `-t` 线程数替换为本机实际值。

### 6.1 `llama-server` Router 预设模板（24 GB 单卡三常驻）

创建 `local-rag-mcp.ini`，显式把三模型均设为启动常驻，并按角色区分 `--embedding`、`--reranking` 与 `--jinja`，注意全局 `[*]` 段里绝不放 `--embedding`、`--reranking` 或过小的 `ctx-size`（防止误盖到其他角色）：

```ini
version = 1

[*]
flash-attn = on
cache-prompt = true

[bge-m3-q8]
model = ./models/bge-m3-Q8_0.gguf
embedding = true
pooling = cls
ctx-size = 2048
batch-size = 2048
ubatch-size = 2048
parallel = 2
n-gpu-layers = 99
threads = 2
load-on-startup = true

[bge-reranker-v2-m3-q8]
model = ./models/bge-reranker-v2-m3-Q8_0.gguf
reranking = true
pooling = rank
ctx-size = 2048
batch-size = 2048
ubatch-size = 2048
parallel = 2
n-gpu-layers = 99
threads = 2
load-on-startup = true

[qwen3-14b-q4]
model = ./models/Qwen3-14B-Q4_K_M.gguf
jinja = true
ctx-size = 65536
parallel = 2
cache-type-k = q8_0
cache-type-v = q8_0
batch-size = 2048
ubatch-size = 512
n-gpu-layers = 99
threads = 4
load-on-startup = true
```

启动 Router 时务必显式传入 `--models-max 3` 防止 LRU 换出，且不要在 Router 命令行上加 `-c`（LCPP-16 证明命令行 `-c` 会覆盖 INI 里每个模型段各自的 `ctx-size`）：

```bash
llama-server \
  --models-preset ./local-rag-mcp.ini \
  --models-max 3 \
  --host 127.0.0.1 --port 8080
```

### 6.2 三进程独立端口与绑核脚本（适合 CPU 与混合主机）

当需要给检索与生成分配严格隔离的 CPU 核心池、或分开监控指标时，改用三进程拆分启动（以下以 8 核主机、Linux `taskset` 为例，macOS 去掉 `taskset -c ...` 仅保留 `-t`）：

```bash
#!/usr/bin/env bash
set -Eeuo pipefail

# 1. Embedding 服务 (:8081) —— 绑定核 0-1，关闭持久 KV 浪费
taskset -c 0-1 llama-server \
  -m ./models/bge-m3-Q8_0.gguf \
  --embedding --pooling cls -fa on \
  -c 2048 -b 2048 -ub 2048 -np 2 -ngl 99 -t 2 \
  --host 127.0.0.1 --port 8081 &

# 2. Reranker 服务 (:8082) —— 绑定核 2-3，-ub 覆盖最长查询加文档对
taskset -c 2-3 llama-server \
  -m ./models/bge-reranker-v2-m3-Q8_0.gguf \
  --reranking --pooling rank -fa on \
  -c 2048 -b 2048 -ub 2048 -np 2 -ngl 99 -t 2 \
  --host 127.0.0.1 --port 8082 &

# 3. 主 Chat + Tool Calling 服务 (:8080) —— 绑定核 4-7，开 --jinja 与前缀缓存
taskset -c 4-7 llama-server \
  -m ./models/Qwen3-14B-Q4_K_M.gguf \
  --jinja -fa on -ctk q8_0 -ctv q8_0 --cache-prompt \
  -c 65536 -np 2 -b 2048 -ub 512 -ngl 99 -t 4 \
  --host 127.0.0.1 --port 8080 &

wait
```

启动后用三条最小 `curl` 冒烟验证三个接口全部就绪：

```bash
# 验证 Embedding 向量输出维度（bge-m3 应返回 1024 维）
curl -s http://127.0.0.1:8081/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"bge-m3-q8","input":["llama.cpp ubatch compute buffer"]}' \
  | python3 -c "import sys,json; d=json.load(sys.stdin)['data'][0]['embedding']; print('dim=', len(d))"

# 验证 Rerank 相关性排序（相关文档得分应显著高于无关文本）
curl -s http://127.0.0.1:8082/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{"model":"bge-reranker-v2-m3-q8","query":"ubatch 截断","documents":["--reranking 要求 -ub 大于单篇文档长度","今天中午吃牛肉面"]}' \
  | python3 -m json.tool

# 验证 --jinja 工具调用返回结构化 tool_calls 而非纯文本
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-14b-q4",
    "messages": [{"role": "user", "content": "读取 README.md 前 10 行"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "read_file",
        "description": "Read lines from a local file",
        "parameters": {
          "type": "object",
          "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
          "required": ["path"]
        }
      }
    }],
    "tool_choice": "auto"
  }' | python3 -m json.tool
```

### 6.3 六类高频故障排障速查表

| 故障现象或报错 | 底层根因 | 精准处置方式 |
|---|---|---|
| 余弦相似度普遍偏高挤在 0.85 以上，召回结果与查询几乎无关 | `--embedding` 下的 `--pooling` 与模型训练方式不匹配（如 Qwen3-Embedding 误用 `mean` 或 bge-m3 误用 `last`），或未做归一化 | 按模型卡核对并显式指定 `--pooling cls`、`mean` 或 `last`，并用已知正负样本对做冒烟回归 |
| `/v1/rerank` 对长技术文档打分严重失真，或直接报输入超长 400 错误 | `--reranking` 进程沿用默认 `-ub 512`，查询加文档对超过 512 token 被截断或拒绝 | 把 `-ub`、`-b` 与 `-c` 同步调至最长文档对之上（推荐 2048），并开启 `-fa on` 防止缓冲二次膨胀 |
| 传了 `tools` 数组但模型把 JSON 写进 `content` 纯文本，`tool_calls` 始终为空 | 启动 `llama-server` 忘了加 `--jinja`，或 GGUF 缺少 `tokenizer.chat_template` | 启动补 `--jinja`；若 GGUF 缺模板则用 `--chat-template-file` 显式挂载官方 `.jinja` 文件 |
| 多轮 MCP 工具调用越聊越慢，每轮都要重新卡顿 2 至 5 秒才吐首字 | 系统提示词里放了动态时间戳，或每轮变更了 `tools` 列表顺序导致 `--cache-prompt` 失配 | 冻结静态系统提示词、按工具名字典序稳定序列化 `tools`，并把动态 RAG 文档置于工具声明之后 |
| 24 GB 单卡用 Router 跑三模型时每次提问都卡顿 4 秒以上 | 未配 `--models-max 3`（默认常按较小上限换出）或未写 `load-on-startup = true`，触发 LRU 反复卸载重载 | 检查 `GET /models` 状态，补齐 `--models-max 3` 与每段 `load-on-startup = true` |
| 三进程同时跑在 CPU 上时，精排与对话速度同时暴跌至单跑时的不到一半 | 三个进程均默认吃满全部逻辑核，线程数超配 3 倍引发 L3 缓存抖动与带宽互抢 | 用 `-t` 划分独立线程预算并用 `taskset` 或 `numactl` 绑核，确保三进程线程数之和不超过物理核心数 |

### 6.4 上线核对清单与适用边界

上线前逐项核对以下八条检查点：

1. **先算账再启动**：用 `sim_local_mcp.py --scenario mem` 核对本机可用内存与目标槽位，确保三模型常驻后仍留有至少 1.0 至 1.5 GiB 安全余量。
2. **锁死检索池化头与截断线**：在配置中显式写明 `--pooling`、`-ub`、`-b` 与 `-fa on`，禁止依赖不透明默认值。
3. **验证检索量化档位**：16 至 24 GB 主机优先选 Q8_0 检索模型，32 GB 主机可选 F16，避免用 Q4_K_M 换取不足 0.4 GiB 的微薄显存节省。
4. **验通 `--jinja` 与惰性 GBNF**：用冒烟 `curl` 确认响应里的 `finish_reason` 为 `tool_calls` 且 `arguments` 为合法 JSON。
5. **压紧 MCP 工具 Schema 体积**：单会话注册工具数尽量控制在 15 个以内，删去冗长示例文字，超过 20 个工具时先用 Embedding 进程做一轮工具路由。
6. **核验前缀缓存命中率**：在 `llama-server` 日志或 `/metrics` 中确认第 2、3 轮 MCP 调用的 `prompt_cache_hit` 覆盖全部系统提示词、工具定义与历史对话。
7. **确认 Router 零换出**：观察 `/models` 与系统磁盘读 IO，确认连续 5 轮 RAG 加工具调用期间无任何子进程重启或权重重载。
8. **隔离计算线程与本地端口**：检索与对话进程仅通过 `--host 127.0.0.1` 绑定本机回环地址，纯 CPU 或混合部署时将三进程 `-t` 之和限制在物理核心数以内。

#### 适用边界

1. **本章所有性能、内存与延迟数字均为离线 CPU 模拟器确定性推算值**：`sim_local_mcp.py` 采用 Roofline 第一性原理与 llama.cpp 源码公式（提交 `5303dd9`）估算 16 GB、24 GB、32 GB 显卡及 8 核 CPU 表现，未在实体 GPU 上录制真实吞吐曲线；不同显卡驱动版本、PCIe 代数、量化配方与真实文档长度分布会造成实测偏差，上机后应使用 `llama-bench`、`/metrics` 与真实业务语料重新校准。
2. **未覆盖多机分布式向量库与并发集群调度**：本章聚焦单机本地检索池（50k 切片级 HNSW）与个人或小团队工作站 MCP 接入；千万级语料分片检索与高并发多租户推理超出 `llama-server` 单机边界，需引入独立向量数据库与集群推理引擎。

#### 参考文献

- [[1]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/llama-context.cpp) llama.cpp 源码 — `src/llama-context.cpp`（提交 `5303dd9`，非因果编码器内存初始化、`n_ubatch` 物理微批与计算图执行）
- [[2]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/tools/server/server-context.cpp) llama.cpp 源码 — `tools/server/server-context.cpp`（`SERVER_TASK_TYPE_EMBEDDING` 与 `SERVER_TASK_TYPE_RERANK` 槽位打包与批处理调度）
- [[3]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/src/llama-graph.cpp) llama.cpp 源码 — `src/llama-graph.cpp`（`LLAMA_POOLING_TYPE_{CLS,MEAN,LAST,RANK}` 池化汇总图构建与双向掩码）
- [[4]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/tools/server/server-task.cpp) llama.cpp 源码 — `tools/server/server-task.cpp`（`/v1/embeddings` 与 `/v1/rerank` 任务拆解及文档拼接模板）
- [[5]](https://modelcontextprotocol.io/specification/2025-06-18) Model Context Protocol Specification（`tools/list`、`tools/call`、`stdio` 与 Streamable HTTP 传输规范）
- [[6]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/docs/function-calling.md) llama.cpp 文档 — `docs/function-calling.md`（`--jinja` 工具调用格式支持、惰性语法约束与 `tool_choice` 行为）
- [[7]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/common/chat.cpp) llama.cpp 源码 — `common/chat.cpp`（Jinja 模板探测、工具 Schema 到 GBNF 语法编译与 `common_chat_parse`）
- [[8]](https://github.com/ggml-org/llama.cpp/blob/5303dd9/tools/server/README.md) llama.cpp 文档 — `tools/server/README.md`（`--embedding`、`--reranking`、`--pooling`、Router 预设与 `/v1/rerank` API 说明）
- [[9]](09-sampling-grammar.md) 本系列 LCPP-09 — 《采样、语法与聊天模板：截断链、温度、惩罚、GBNF 和模板》
- [[10]](16-router-ops.md) 本系列 LCPP-16 — 《路由与运维：多模型、预设、内存余量和监控》

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-llama/blob/main/colab/24-embedding-rerank-mcp.ipynb) · 上一章：[LCPP-23｜实战｜一张卡跑 Qwen4-35B-A3B：PLE 懒加载、QSA 索引缓存与量化分账](./23-qwen4-35b-a3b.md) · [目录](./README.md)
