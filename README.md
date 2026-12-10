# AI Infra 开源项目导航

一份面向大模型基础设施（AI Infra）方向的**开源项目索引与上手指南**。按技术方向归类，每个项目标注定位、语言、适合读什么、怎么开始贡献。

> 整理这份清单的初衷：AI Infra 的知识几乎全部沉淀在开源代码里，但项目分散、命名混乱、新人很难判断该从哪个入手。这里把「方向 → 项目 → 读什么 → 贡献入口」串成一条线。
>
> 配套内容：[AI Infra 岗位招聘](https://github.com/tuyaxiaowan-svg/ai-infra-hiring)（北京 / 上海 / 杭州）——🔥 6 个岗位持续在招（2026-12-10 更新），想直接聊机会的看这里。

**数据说明**：星标数与活跃度核验于 2026-12-07，会随时间变化；仓库状态（归档 / 停更）请以打开链接时的实际情况为准。欢迎提 Issue 补充或更正。

---

## 目录

| 方向 | 一句话 | 对应能力 |
| --- | --- | --- |
| [01 推理引擎](#01-推理引擎) | 让模型跑得更快更省 | 量化、KV Cache、投机解码、PD 分离 |
| [02 算子与编译](#02-算子与编译) | 把热点计算压到硬件极限 | CUDA / Triton、Attention / GEMM / MoE 优化 |
| [03 训练与 RL](#03-训练与-rl) | 大规模训练与强化学习后训练 | 并行策略、Rollout、PPO / GRPO |
| [04 调度与容器](#04-调度与容器) | 把算力切好、用满 | K8s 调度、Gang 调度、QoS、镜像加速 |
| [05 内核与可观测](#05-内核与可观测) | 从 OS 层找性能 | eBPF、sched_ext、cgroup |
| [06 自动化与评测](#06-自动化与评测) | 让系统自己变快 | AI for Systems、基准、代码生成 |

---

## 01 推理引擎

线上推理的核心战场。评价指标通常不是「能不能跑」，而是 **TTFT、TPOT、吞吐、显存占用、单位 token 成本**。

| 项目 | 星标 | 语言 | 定位 |
| --- | --- | --- | --- |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | 98k | Python | 高吞吐、显存高效的 LLM 推理与服务引擎，事实标准之一 |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 39k | Python | 高性能服务框架，RadixAttention 前缀缓存、PD 分离等设计有代表性 |
| [NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) | 15k | Python | NVIDIA 官方推理栈，Python API 定义模型 + 深度算子融合优化 |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | 138k | C++ | 纯 C/C++ 推理，端侧与 CPU 场景首选，量化生态（GGUF）源头 |
| [InternLM/lmdeploy](https://github.com/InternLM/lmdeploy) | 8k | Python | 压缩、部署、服务一体化工具链，TurboMind 引擎 |
| [LMCache/LMCache](https://github.com/LMCache/LMCache) | 12k | Python | 独立 KV Cache 层，做跨请求 / 跨节点的缓存复用与卸载 |
| [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) | 7k | C++ | Kimi 背后的服务平台，KV Cache 中心化与 PD 分离的工程实现 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 3k | Python | vLLM 在昇腾上的社区硬件插件，国产芯片适配的参考样本 |
| [vllm-project/llm-compressor](https://github.com/vllm-project/llm-compressor) | 4k | Python | 面向 vLLM 生产的量化 / 压缩工具链 |

**建议读法**：先在 vLLM 或 SGLang 里跑通一次 profiling，弄清 Prefill 与 Decode 各自的瓶颈在哪；再去看 Mooncake / LMCache 理解 KV Cache 怎么被当成一等公民来调度。国产芯片方向可以从 vllm-ascend 入手，它把「框架 × 硬件」的适配边界暴露得很清楚。

**贡献入口**：先从标了 `good first issue` 的 issue 开始；推理引擎类项目对首次 PR 比较友好，但**性能相关的 PR 必须附带 benchmark 前后对比**，否则基本不会被 merge。

---

## 02 算子与编译

性能优化的最后一公里。这里的门槛最高，但可验证的战绩也最硬——一个算子快了多少倍，benchmark 说了算。

| 项目 | 星标 | 语言 | 定位 |
| --- | --- | --- | --- |
| [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) | 25k | Python | 高效精确 Attention 实现，IO 感知算法设计的经典范本 |
| [triton-lang/triton](https://github.com/triton-lang/triton) | 20k | MLIR | Triton 语言与编译器，用 Python 写 GPU kernel 的主流路径 |
| [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) | 11k | C++ | CUDA 模板与 Python DSL，做高性能线性代数（GEMM）的基础库 |
| [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | 9k | CUDA | 干净高效的 GPU BLAS kernel 库，FP8 GEMM 实战参考 |
| [tile-ai/tilelang](https://github.com/tile-ai/tilelang) | 9k | Python | 面向 GPU / CPU / 加速器的 kernel DSL，Tile 级抽象 |
| [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) | 7k | CUDA | 面向 LLM 服务的 kernel 库，JIT 编译 + Attention / 采样等热点 |
| [apache/tvm](https://github.com/apache/tvm) | 14k | Python | 机器学习编译器框架，自动调优（MetaSchedule）方向的经典项目 |
| [NVIDIA/TransformerEngine](https://github.com/NVIDIA/TransformerEngine) | 3.6k | Python | Transformer 加速库，FP8 / FP4 低精度训练与推理 |
| [facebookresearch/xformers](https://github.com/facebookresearch/xformers) | 10k | Python | 可组合的 Transformer 构建块集合，含多种高效 Attention |

**建议读法**：从 FlashAttention 的论文和代码入手——它把「为什么慢」讲得最清楚（不是算力不够，是访存）。接着用 Triton 自己写一个融合算子，理解 tile 划分与内存层次；再去看 CUTLASS / DeepGEMM 理解 GEMM 为什么能做到接近峰值。

**贡献入口**：算子项目欢迎「新增硬件支持」和「新算子实现」，这类 PR 路径清晰。但要注意，**上游对正确性要求极严**，务必带上与参考实现的数值对齐验证。

---

## 03 训练与 RL

RL 后训练是当前最吃 Infra 的场景：Rollout 要推理、训练要反向、中间还要对齐权重，资源特征与纯训练完全不同。

| 项目 | 星标 | 语言 | 定位 |
| --- | --- | --- | --- |
| [verl-project/verl](https://github.com/verl-project/verl) | 24k | Python | HybridFlow：灵活高效的 RL 后训练框架，工业界使用广泛 |
| [THUDM/slime](https://github.com/THUDM/slime) | 9k | Python | 面向 RL Scaling 的 LLM 训练框架 |
| [areal-project/AReaL](https://github.com/areal-project/AReaL) | 6k | Python | 面向 LLM Agent 应用的 RL 框架，强调简单灵活 |
| [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | 10k | Python | 基于 Ray 的 Agentic RL 框架，支持 PPO / DAPO / REINFORCE++ 等 |
| [huggingface/trl](https://github.com/huggingface/trl) | 20k | Python | Transformers 生态的 RL 训练库，适合快速上手算法侧 |
| [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | 19k | Python | 大规模 Transformer 训练，并行策略（TP / PP / DP / CP）的教科书实现 |
| [deepspeedai/DeepSpeed](https://github.com/deepspeedai/DeepSpeed) | 43k | Python | 分布式训练与推理优化库，ZeRO 显存优化出自这里 |
| [pytorch/torchtitan](https://github.com/pytorch/torchtitan) | 6k | Python | PyTorch 原生的生成式 AI 训练平台，代码相对简洁 |
| [NVIDIA/nccl](https://github.com/NVIDIA/nccl) | 5k | C++ | 多 GPU 集合通信原语，分布式训练的通信底座 |

**建议读法**：算法侧从 TRL 起步最快；想做 RL Infra 就读 verl 的 Rollout 与训练协同调度设计。Megatron-LM 是理解并行策略绕不开的，但代码量较大，建议配合论文读。

**注意**：昇腾方向的 [Ascend/MindSpeed-RL](https://github.com/Ascend/MindSpeed-RL) 公开仓库信号很弱（星标与活跃度都很低），实际开发多在内部生态进行，公开资料请以昇腾官方文档为准。

---

## 04 调度与容器

决定「一集群卡到底用出了几成」的地方。RL 场景下还要面对 Rollout 与 Trainer 的资源错配，调度复杂度更高。

| 项目 | 星标 | 语言 | 定位 |
| --- | --- | --- | --- |
| [volcano-sh/volcano](https://github.com/volcano-sh/volcano) | 6k | Go | 云原生批处理系统（CNCF 项目），Gang 调度与队列管理 |
| [kubernetes-sigs/kueue](https://github.com/kubernetes-sigs/kueue) | 3.2k | Go | K8s 原生的作业排队与配额调度 |
| [koordinator-sh/koordinator](https://github.com/koordinator-sh/koordinator) | 1.8k | Go | 基于 QoS 的调度系统，做混部与在离线协同 |
| [kubernetes-sigs/scheduler-plugins](https://github.com/kubernetes-sigs/scheduler-plugins) | 1.3k | Go | 基于 Scheduler Framework 的树外调度插件集合 |
| [kubernetes-sigs/jobset](https://github.com/kubernetes-sigs/jobset) | 351 | Python | 面向分布式训练与 HPC 的 K8s 原生 API |
| [NVIDIA/gpu-operator](https://github.com/NVIDIA/gpu-operator) | 3k | Go | 在 K8s 上自动化管理 GPU 驱动与运行时 |
| [kserve/kserve](https://github.com/kserve/kserve) | 6.3k | Go | K8s 上标准化的分布式推理平台，多框架统一部署 |
| [kuberay-project/kuberay](https://github.com/kuberay-project/kuberay) | 2.8k | Go | 在 K8s 上运行 Ray 应用的工具集 |
| [containerd/containerd](https://github.com/containerd/containerd) | 21k | Go | 容器运行时事实标准，CRI 实现 |
| [dragonflyoss/nydus](https://github.com/dragonflyoss/nydus) | 1.7k | Rust | 按需加载的镜像文件系统框架，冷启动加速 |
| [dragonflyoss/dragonfly](https://github.com/dragonflyoss/dragonfly) | 3.4k | Go | P2P 数据分发与镜像加速 |

**建议读法**：先读 Kubernetes Scheduler Framework 的扩展点设计，再看 Volcano 的 Gang 调度与 Kueue 的配额模型——这两条路线分别代表「怎么排」和「怎么限额」。容器冷启动方向从 nydus 入手，它把镜像分层加载讲得很清楚。

**贡献入口**：调度类项目对文档、测试、E2E 用例的 PR 需求一直存在，是相对容易拿到合并的路径。

---

## 05 内核与可观测

前面四个方向都在用户态，这一层往下。调优空间大，但门槛也高——GitHub 上的信号比上层弱很多，因为内核开发大量发生在 LKML 邮件列表而非 GitHub。

| 项目 | 星标 | 语言 | 定位 |
| --- | --- | --- | --- |
| [sched-ext/scx](https://github.com/sched-ext/scx) | 2.3k | C | sched_ext 调度器与工具集，用 eBPF 写内核调度策略 |
| [cilium/ebpf](https://github.com/cilium/ebpf) | 8k | Go | 纯 Go 的 eBPF 库，加载 / 挂载 / 读取内核程序 |
| [libbpf/libbpf](https://github.com/libbpf/libbpf) | 2.8k | C | libbpf 独立构建镜像，C 侧 eBPF 标准库 |
| [opencontainers/runc](https://github.com/opencontainers/runc) | 13.6k | Go | 按 OCI 规范创建与运行容器，namespace / cgroup 的直接实现 |

**建议读法**：从 cilium/ebpf 写第一个 eBPF 程序开始，理解 hook 与 map 的机制；再读 scx 看 eBPF 如何接管调度器。内核侧想做出可验证的成果，建议**直接订阅 LKML 邮件列表**——那里才是内核社区的真实协作现场，GitHub 上只能看到镜像。

---

## 06 自动化与评测

把「人工调参」变成「系统自动优化」，也是 RSI（递归自我改进）方向的技术底座。

| 项目 | 星标 | 语言 | 定位 |
| --- | --- | --- | --- |
| [ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench) | 1.4k | Jupyter | 「LLM 能不能写 GPU kernel」基准与工具链 |
| [mlcommons/inference](https://github.com/mlcommons/inference) | 1.7k | Python | MLPerf 推理基准参考实现，工业界性能对比的标准 |
| [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | 14.6k | Python | 少样本语言模型评测框架 |
| [triton-inference-server/server](https://github.com/triton-inference-server/server) | 11k | Python | NVIDIA 通用推理服务器，支持多框架与动态批处理 |

**关于自动化科研**：早期项目如 [SakanaAI/AI-Scientist](https://github.com/SakanaAI/AI-Scientist) 很有启发性，但最近一次代码更新已是一年前（核验于 2026-12-07），更适合作为论文阅读材料而非工程参考。KernelBench 同样更新偏慢，注意结合最新论文判断方向。

---

## 怎么开始贡献

给想进入这个方向的人一条可执行路径：

1. **选一个方向，不要铺开。** 六个方向的知识重叠度比想象中高（推理和算子几乎共用一套 profiling 能力），但先在一个点上做出可验证的东西，比每个方向都看一遍有用得多。
2. **先复现，再优化。** 找到项目的 benchmark 脚本，自己跑一遍基线。几乎所有性能相关的 PR 都需要这个基线。
3. **从文档、测试、小修开始。** 第一次 PR 不必是性能优化。修一个 typo、补一个边界用例、写清一段文档，都是真实贡献，也让你熟悉上游的 review 流程。
4. **带上数据说话。** 「快了」不够，要说清快在哪个场景、哪个指标、多少幅度、怎么复现。
5. **关注 merge 记录而非 star 数。** 看一个项目的 Contributors 页与近期 merged PR，能快速判断它对外部贡献的开放程度。

## 关于这份清单

- 只收录**公开可访问**的开源项目，不含任何非公开信息。
- 项目按「方向」而非「热度」组织，因为热度会变，而技术分类相对稳定。
- 星标仅作规模参考，**不代表技术含量或贡献难度**。
- 有遗漏或错误，欢迎提 Issue 或 PR。

---

**相关**：[AI Infra 岗位招聘](https://github.com/tuyaxiaowan-svg/ai-infra-hiring) · 六个方向在招（云平台后端 / 大模型推理 / 算子开发 / RL 算法 / 资源调度与 OS / RSI），base 北京、上海、杭州
