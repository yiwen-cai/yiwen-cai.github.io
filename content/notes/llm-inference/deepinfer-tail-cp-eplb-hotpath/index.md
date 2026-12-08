+++
title = '把尾巴税、跨卡通信与权重重排压进热路径：从 DeepInfer 12/01 更新看推理系统的四道边界'
date = 2026-12-08
draft = false
summary = 'DeepInfer 三部曲收官篇：锚定 2026-12-01 主线更新（70081482），拆解 Decode 目标采样单图捕获与 UVA 零拷贝、运行时四块去气泡拼图、CP 下 C2 本地先压再广播的 1/8 收益与倒亏反转，以及双平台设备化 EPLB 与昇腾 950DT SHMEM UDMA 搬运。'
tags = ['LLM 推理', 'DeepInfer', 'CUDA Graph', 'Context Parallel', 'EPLB', 'Ascend NPU']
showReadingTime = true
showTableOfContents = true
+++

{{< katex >}}

> 本文为 DeepInfer 源码拆解三部曲的收官篇，承接上篇 [《推理引擎的三本账：从 DeepInfer 看状态、时间与确定性》](/notes/llm-inference/deepinfer-three-ledgers/)（引擎调度三本账）与中篇 [《从 GPU 换到 Ascend 950DT：从 DeepInfer 四组算子看 NPU 优化的硬件约束与跨平台取舍》](/notes/llm-inference/deepinfer-ascend-npu-tradeoffs/)（950DT 算子硬件约束），聚焦端到端热路径上的“尾巴税”、跨卡通信与动态权重重排。
>
> **源码与验证边界**：全文核验固定在 2026-12-01 更新后的主仓快照 [`DeepInfer@70081482`](https://github.com/deepseek-ai/DeepInfer/tree/700814822b63fd04b73146b7deb346380cd90351)（相对前两篇基线 `a679bb86` 含 259 个文件变更）及六个子模块精确快照——[`DeepEP@091d5083`](https://github.com/deepseek-ai/DeepEP/tree/091d508330867de3e77c00c2c1afda14bb6e1219)、[`DeepEP-Ascend@f5ea3045`](https://github.com/deepseek-ai/DeepEP-Ascend/tree/f5ea3045ba7f5c181b10f804f1eabd572db7b431)、[`DeepGEMM@09e7d8e7`](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf)、[`DeepGEMM-Ascend@fd5d22d8`](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7)、[`DeepSelect@e90f1130`](https://github.com/deepseek-ai/DeepSelect/tree/e90f113014a2b8ad49082ecc4829c4511b1e9c13) 与 [`FlashMLA@bfba1fdf`](https://github.com/deepseek-ai/FlashMLA/tree/bfba1fdfafc28fd9eb9b8e91319033976339940c)。本文属于源码核验与纸面字节/周期账本，**不含自主 NVIDIA SM100 或 Ascend 950DT 硬件实测**；仓库 Q&A 中披露的生产指标（单集群日服务 `155T tokens`，错峰定价下 SM100 `US$47.5`/卡时、950DT-PC16 UBL128 `US$17.6`/卡时）仅作为官方文档引用，不混同于复现结果。[^1]

主干 Transformer 的 GEMM 和 Attention 越压越快之后，真正卡住端到端延迟与吞吐的，往往不再是“主计算不够快”，而是四块藏在边角里的系统税：**每步 Decode 尾部的采样与结构化输出掩码、主机侧的碎小调度/拷贝/页表气泡、Context Parallel 下跨卡搬运的未压缩中间张量，以及 Wide-EP 里周期性停顿的专家重排**。

通读 DeepInfer 12/01 更新，这四块改动表面上都在做“把慢路径塞进热路径”，细算字节账和并发边界后，却有四个极其反直觉的结论：

1. **敢让 GPU 核直接跨 PCIe 读写 CPU 内存，反而更快**：Decode 目标采样不仅被整条捕获进单一 CUDA Graph，还用 UVA 零拷贝让核直接跨 PCIe 读 CPU 上的结构化输出 bitmask、直接把采样结果写回 pinned CPU——前提是这里卡的是提交与排队延迟，而不是 PCIe 带宽。
2. **H2D 搬运总量一字节没少，多做一次 CPU `memcpy` 却更快**：小张量被主动拷进 pinned 暂存区聚包提交，但超过 `64 KiB` 的张量必须放手直传；同时受限于驱动差异，CUDA 13 批量拷贝 `cuMemcpyBatchAsync` 在源码里只用于 `DeviceToDevice`，主机侧聚包因此成了真正的减税主力。
3. **跨卡主干流量精确压到 `1/8`，换个负载分布却能倒亏到 `1.125×` 甚至 `8.125×`**：CP 下 C2 本地先压再广播在长序列上能省近 `87%` 通信量，但为了承接半组残余与回退而并发补传的 FP32 尾巴，在海量极短请求凑批时会彻底翻转收益。
4. **为了全局更快，EPLB 故意放弃“各卡均值相等”，昇腾 Prefill 故意退回“开 CPU 同步”**：按步峰值之和贪心会主动接受不对称的均值来拆开同峰热点副本；而中篇算过的 $P$ 倍显存膨胀账，在 12/01 的 NPU YOCO compact Prefill 上被正式兑现成了“用一次同步换不 OOM”。

下面沿着这四道边界，逐一算清物理账本、源码硬不变量，以及**绝对不能照搬的伪优化反例**。

---

## 一、Decode 目标采样单图捕获与 UVA 零拷贝：何时敢跨 PCIe 直读直写？

当主模型前向与 DFlash 草稿头都进入 CUDA Graph 之后，每步 Decode 尾部那段「隐状态 gather → RMSNorm + LM Head 词表投影 → 结构化输出 bitmask 掩码 → Top-K 裁切与草稿对齐 → 融合采样/拒绝验证 → 前缀接受裁决 → 结果回传 CPU」如果继续留在 Python eager 路径上，就会暴露成一连串小核发射、临时张量分配与碎小 H2D/D2H 拷贝气泡。

DeepInfer 12/01 的解法是：把整条 Decode 目标采样与投机验证链收进**一张单一的 `TargetSamplingCudaGraphRunner`**：主模型图（Main Graph）、目标采样图（Target Sampling Graph）与草稿图（DFlash Graph）**同流顺序重放、共享同一个 Graph 内存池**，同时把结构化输出掩码与最终采样结果全部切到 **UVA 零拷贝 pinned-host I/O**。[^2]

### 1. 张量“膨胀 → 坍缩”账本：把 `189 MiB` 峰值关进共享池，只让 KiB 级标量过 PCIe

以 DeepSeek-V4.1 典型 Decode 捕获档位为例算一笔精确字节账：设最大并发请求 $B_{\max} = 64$、草稿步数 $S = 5$（档位行数 $Q = B_{\max}(S + 1) = 384$）、隐藏维 $H = 7168$、词表 $V = 129{,}280$（按 `32` bit 打包为 `4,040` 个 `int32` 字）、候选裁切 `force_topk` $K = 2048$。

![Decode 目标采样单图捕获与三内存域张量轮廓](target-sampling-uva-pipeline.svg)

*图 1：Decode 目标采样与投机验证的 8 阶段流水与三内存域分工。体积峰值 `[Q, V]` FP32（`189.4 MiB`）被完全关进共享 Graph 临时池消化；跨 PCIe 的 UVA 零拷贝仅承载按需激活的 bitmask 行与 KiB 级最终标量结果。*

整条链路在三个内存域之间的体量落差达到三个数量级：

| 内存域 | 代表张量（$B=64, S=5 \Rightarrow Q=384$） | 精确体量 | 生命周期与关键设计 |
| :--- | :--- | ---: | :--- |
| **Graph 共享临时池** | Stage 2 全词表 `logits` `[384, 129280]` FP32 | **`189.37 MiB`** | Stage 2 诞生，Stage 4 裁切至 `[384, 2048]` FP32+int32（`6.00 MiB`，缩 `63.1×`），Stage 5 结束即释放；借用主图临时池，**新增常驻显存为 `0`** |
| **GPU 持久交接面** | Stage 0 固定隐状态 `[384, 7168]` BF16 + 展开控制与 GPU 输出 | **`5.25 MiB`** + `~13.3 KiB` | 图外地址固化；gather 只覆写活跃前 $Q_{\text{live}}$ 行，**padding 尾行免清零**（Norm/GEMM 逐行独立，验证核凭控制位跳过） |
| **Pinned CPU（UVA 读）** | `row_mask [384]` bool + `bitmask [384, 4040]` int32（`15.78 KiB/行`） | `384 B` ～ **`1.48 MiB`**（25% 活跃） | 全池 `5.92 MiB` 驻留主机；未激活行（`so_mask = False`）在核内**先短路跳过、不碰 PCIe**，免去每轮清零旧 bitmask |
| **Pinned CPU（UVA 写）** | `sampled [64]` + `verified [384]` + `ftp [64]` + `stats [5]` | **`3.81 KiB`**（默认） | Stage 6/7 末核尾部直写主机，**零独立 D2H 拷贝**（即便开启 `sum_smaller_probs` + 草稿 logprob 也仅 `~7.1 KiB`） |

图外与图内的职责切分也极其干净：
- **图外两步压平动态性**：Stage 0 把主模型输出隐状态原地 `gather` 进采样图绑定的固定切片；Stage 1 只发射 **1 个融合核 `prepare_verification_input`**，把变长请求级参数（温度、top-p/top-k、种子、位置等）按 `seqlens_q` 展开进静态 `[Q]` 槽位，顺手经 UVA 读入 pinned CPU 的逐行开关 `row_mask`，并给多余档位尾行填上中性 padding（`row_to_req = -1`、`is_verify = False`、`so_mask = False`）。[^3]
- **为什么敢让核跨 PCIe 读写 CPU 内存**：算一下传输时间就明白了。按 PCIe Gen5 单向有效带宽约 `55 GB/s` 估算，`3.81 KiB` 输出直写的纯线速传输不到 `0.1 µs`；即便 25% 行启用了结构化输出约束，实读 `96 × 15.78 KiB = 1.48 MiB` 的纯传输也仅约 `28 µs`，且 CUDA 侧 `apply_token_bitmask` 在活跃行上只对被禁用的词表项落写 `-inf`、合法项原地不动。这里真正的瓶颈是独立 `H2D/D2H` 的驱动提交、流同步与排队延迟，而不是 PCIe 带宽；把它融进计算核尾部零拷贝直读直写，正好砍掉整段主机往返与事件气泡。[^4]
- **零侵入的 launcher 边界技巧**：`MappedHostMemoryTensor` 并不是什么黑魔法迁移，而是一个刻意局限在 TileLang Cython launcher 调用边界的轻量子类——底层 storage、dispatch key 和 `is_cuda` 全留 CPU，仅覆写 Python 层 `device` 属性骗过 launcher 的设备校验，再把 UVA 同地址映射（昇腾侧由全局 `pinned_mem_register` 保证）的裸 `data_ptr()` 直接交进 kernel。源码注释甚至直白写明：严禁把它注册成 module buffer 或拿它做通用 PyTorch 运算。[^5]

### 2. 生命周期红线与绝对禁用的反例

CUDA Graph **只捕获虚拟地址指针，不快照内存内容**。当图内核直接读写可复用的 pinned CPU 缓冲时，同步边界只要错一步就是静默数据损坏：

- **硬红线：`replay_done` 必须记录在 Graph Capture 外部**：`TargetSamplingCudaGraphRunner` 在每次 `data.graph.replay()` **之后**的外部主 stream 上调用 `self.replay_done.record(torch.cuda.current_stream())`，并挂到 `so_mask_buffer.pending_read`。源码注释点破了要害：不能把事件录进图内节点，必须让下轮 CPU 状态机覆写 `bitmask` 前（`SoMaskBuffer.wait_for_read()`）等待的是**整次重放的全部捕获读者真正完工**。这把事件锁与 Worker 的 `sample_end_evt` 共同护住双向栅栏：一侧防 CPU 提前覆写正在被 GPU 读取的 `bitmask`，另一侧保证 CPU 后处理在下一轮采样图覆写 pinned 输出前完成消费。[^2][^4]
- **明确拒绝的伪优化反例**：
  1. **把几十 MiB 图像/多模态特征或被多块反复重读的张量套用 UVA 零拷贝**：PCIe Gen5（`~55 GB/s`）与 SM100 HBM（`~8 TB/s`）相差超过两个数量级（约 `145×`）。`64 MiB` 张量单次过 PCIe 就要耗掉约 `1.2 ms`，若被多个 threadblock 反复读取更会直接撞穿 PCIe 带宽墙；UVA 零拷贝只适用于“单次读/写、体量 KiB 到低 MiB、延迟主导”的窄接口。
  2. **跳过图外完成事件、靠“经验上上一轮应该算完了”就原地覆写 pinned bitmask**：一旦某步遇到抢占、抖动或异常长尾，GPU 读到的就是新旧两轮拼在一起的脏位图，模型会吐出违反语法的合法词表外 token 且极难复现。

---

## 二、其余四块运行时去气泡拼图：消除主机、提交与页表税

把采样尾巴压进单图之后，12/01 更新还同步补齐了四块分布在调度、拷贝、进程通信与内存分配里的“主机/页表税”拼图。它们代码各自只有百余行，却各自守着一条极其清晰的工程判据。

### 1. Prefill ZOS：设备接管的唯一判据是“CPU 调度时刻是否确知”

上篇拆过 Decode 阶段的 ZOS（Zero-Overhead Batch Scheduler）；12/01 把 ZOS 异步重叠扩展到了 **Prefill + Decode 全阶段**——不再区分 prompt 还是 decode，每步都在当前 `Forward` 期间重叠执行上一步的 `PostProcess`。[^6]

但 Prefill 末 chunk 紧接首步 Decode 时，哪些活要交给 GPU 修正、哪些活能省掉？看 `worker.py` 里的一行判断就彻底通透了：

```python
# Prefill has no real drafts: its CPU lengths are exact, but first-decode tokens still need device gathering.
need_gpu_qk_correction = not prev.is_prompt
```

这背后只有一条统一判据——**某项信息在 CPU 调度下一轮的那一刻，是否已经数学确知**：
- **长度账（`seqlens_q` / `seqlens_k`）**：Prefill 没有草稿拒收的不确定性（同理，`nextn == 0` 关投机解码时也不存在拒收），末 chunk 结束后 `seqlen_k` 必然精确推进，CPU 侧就能把长度算准，**直接免掉 GPU 侧的 `compute_seqlens_k_zos` 与动态置信度重算核**；
- **Token 账（首步输入 token ID）**：虽然长度确知，但 Prefill 刚采出的第一个输出 token 仍躺在显存里、尚未同步回 CPU，因此首步 Decode 仍必须通过设备侧 D2D gather 把 `prev_sampled_token_ids` 与占位草稿接进输入；
- **异常路径硬门禁**：在途 Prefill 已经计入调度器的缓存推进与 KV 预留，因此源码在 `Scheduler::abort_sequence` 门口竖了硬断言——**在途 Prefill 必须先 flush 落账再 abort**（否则直接抛出 `Flush in-flight prefill before aborting request`），绝不允许带着未结算的设备写入提前释放 KV/state 或图像缓冲。[^6]

### 2. `64 KiB` 分层批量 H2D 与 CUDA 13 `cuMemcpyBatchAsync`

每步准备模型输入元数据，往往要从 CPU 往设备搬运十几个几百字节到几 KiB 的小张量。`csrc/copy_streams.cpp` 把 `to_device` 拆成一条分层流水线：
- 用 `std::stable_partition` 以 **`kMaxStagedTensorBytes = 64 KiB`** 划界，所有非空小张量（且 `small_count > 1`）先在 CPU 端 `std::memcpy` 进同一块 `256 B` 对齐的 pinned 暂存区，合并成 **1 次 DMA** 搬入共享设备大 buffer，再通过 `as_strided` 切回各自的连续视图；
- 超过 `64 KiB` 的大张量（如 128k token 数组、图像数据）跳过暂存区，直接零拷贝注册进 batch；
- 整个批次在独立 `copy_stream` 上提交，并由 `recordDataPtrOnStream` + `Event::block(caller)` 把所有权与时序干净交回主计算流。[^7]

更有意思的是下沉一层看 `csrc/cuda_utils.cpp` 的 `MemcpyBatch::submit`：
- 源码虽然引入了 CUDA 13 的 `cuMemcpyBatchAsync`（并且因该 API 拒绝 legacy stream，遇到默认流时会自动经 pool stream 桥接再回汇，零主机同步），但**明确只对 `DeviceToDevice` 走 `cuMemcpyBatchAsync`**；
- 对 `HostToDevice` / `DeviceToHost`，源码注释说明受影响的 CUDA 驱动仍须回退普通 `cuMemcpyAsync` 循环——这恰恰解释了为什么 `64 KiB` CPU 侧聚包至关重要：**无论是否进暂存区，跨 PCIe 的总字节量一字节没少**，它真正做的是拿极便宜的几微秒 CPU `memcpy` 聚包税，去换掉十几次碎小 `cuMemcpyAsync` / `aclrtMemcpyAsync` 的提交税；反之，如果把几十 MiB 图像也塞进暂存区多拷一遍，不仅占满主机内存带宽，还会把聚包税放大到纯亏。[^7]

### 3. C++ 无锁 SPMC 共享内存广播：极低延迟的代价是“全组同生共死”

单机多卡下用 Python/Gloo 广播每步调度元数据会有明显序列化与内核态唤醒税。12/01 新增的 `csrc/shm_broadcast.cpp` 实现了一条单写多读（SPMC）无锁环形字节流，并在 `shm_broadcast.py` 上封成 `8 B` 长度头 + `pickle` 帧（跨机 CP 自动退回 `ProcessGroup`）：[^8]
- **布局与无锁同步**：`buf_size` 强制为 2 的幂（位掩码取模免除法），尾部紧接 `world_size` 个 `std::atomic<size_t>` 单调累计游标；构成两条严格的 `happens-before` 边——正向是 writer 写完后 `release` 写 `head[0]`、reader `acquire` 读 `head[0]`；反向是 reader 拷完后 `release` 写 `head[r]`、writer 在 `acquire_buffer()` 循环扫完所有 reader 的 `relaxed` 游标后**统一插一道 `std::atomic_thread_fence(acquire)`**（注释特地警告：这道 fence 若错挪到循环 load 之前就会丢失同步边）。
- **防超长消息死锁**：`send`/`recv` 单次推进步长上限锁死为 **`max_step = buf_size / 2`**，把超过环长的消息拆成半环流水发布，让 reader 边消费边还空间，根除“writer 等空位、reader 等整包”的互等死锁。
- **严禁照搬的容错边界**：等待全程释放 GIL 做纯用户态 `cpu_relax()`（x86 `pause` / arm64 `yield`）自旋，**不进内核态、无超时、无存活检测**——任意一个对端异常退出都会令其余进程永久自旋；且全组 `barrier` 挂载完成后 rank 0 立刻调用 `unlink_name()` 摘除 `/dev/shm` 入口（防 `SIGKILL` 残留泄漏），**此后不支持单节点热重连，只能全组重启**。这在同生共死的推理子进程组里极其高效，但**严禁照搬到需要单点热容错或动态重连的集群服务中**。

### 4. Buddy 连续块分配与昇腾 `1 GiB` 大页 KV

Paged KV Cache 运行久了之后，传统 FIFO freelist 会把单条长序列的物理块打碎散落在几十 GiB 显存各处，既削弱预取局部性，也让大跨度页表 TLB 压力飙升。12/01 从软硬件两头同时收口：
- **逻辑连续性（`csrc/engine/block_allocator.cpp`）**：新增可选的 `BuddyBlockAllocator`（通过 `DEEPINFER_KV_BLOCK_ALLOCATOR=buddy` 启用，state slot 仍走 freelist）：批量申请 `allocate_batch` 优先切最大连续空闲块，单步追加 `allocate_next(last)` 先探测 `last + 1` 紧邻块是否空闲；批量释放 `free_batch` 先扫出最长连续升序区间按最大 `order` 释放并沿 `block_id ^ (1 << order)` 逐级合并。[^9]
- **物理大页（`csrc/asc_utils.cpp` & `cache_engine.py`）**：在昇腾 NPU 上，非 profiling 状态的真实 KV Cache 分配强制走 **`ACL_MEM_MALLOC_HUGE1G_ONLY`** 并按 `1 GiB` 粒度向上对齐（其他张量走 `ACL_MEM_MALLOC_HUGE_FIRST`）；同时 NPU 跨进程 IPC 导出硬校验 `2 MiB` 地址对齐并显式关闭 PID 白名单校验（避免跨进程 `507899` 报错）。把几十 GiB KV 装进几十条 `1 GiB` 大页条目，直接砍掉随机访问 Paged KV 时的 TLB miss 税。[^9]

---

## 三、CP 下 C2 本地先压再广播：`1/8` 收益与 `1.125×`（实装 `8.125×`）倒亏反转

在 Context Parallel（CP）长文本 Prefill 路径中，V4.1 的压缩注意力（C2，`compress_ratio = 2`）每层都要把投影后的 `(score, latent)`（形状 `[rows, 2 × dim]`，FP32）汇总成压缩后的 KV 并写入缓存。旧做法简单粗暴：先把各卡的原始 FP32 `(score, latent)` 全量 `all_gather`，再在各卡本地做 C2 压缩。

12/01 在 `cp_compress.py` 里把顺序反了过来——**先在各 CP rank 本地把完整的 C2 压缩组压成 BF16，再跨卡广播**。这笔改造最迷人的地方在于：它的收益方程不仅能精确算到 `1/8`，还能精确算出在什么请求分布下会**直接倒亏**。[^10]

### 1. 三个 `2×` 连乘压出 `1/8`，与零主机同步的设备侧规划

当 CP 镜像布局按压缩组对齐（同一绝对 C2 组的相邻 `2` 个 token 落在同一 rank 的相邻行）后，每卡可以先在本地把完整组压完再发起 `cp.all_gather(local)`。主干跨卡流量连吃三个 `2×` 折扣：

$$\frac{\text{新主干每 token 字节}}{\text{旧全量每 token 字节}} = \underbrace{\frac{2\;\text{B}}{4\;\text{B}}}_{\text{FP32} \to \text{BF16}} \times \underbrace{\frac{1}{2}}_{\text{(score, latent)} \to \text{latent}} \times \underbrace{\frac{1}{2}}_{C=2\text{ 两 token 合一槽}} = \frac{1 \cdot d}{8 \cdot d} = \frac{1}{8}$$

省下了整整 **`87.5%`** 的主干通信字节。同时，为了不因构造重排下标把 GPU 拉回 CPU 同步，源码专门写了一个设备侧规划核 `cp_compress_plan`，仅凭已有的 `cu_seqlens_q/k`、压缩前缀与镜像索引，一次性在设备上算出 `local_index`、`reverse`、`tail_index`、`tail_gather` 与 `tail_cuq` 全部索引表。[^10]

### 2. 为什么必须并发补传 FP32 尾巴？以及两阶段防 WAR 竞态

问题来了：既然本地已经把完整 C2 组压成 BF16 广播了，为什么 `cp_compress.py` 紧接着还要并发发起第二条 `wait_tail = cp.all_gather(gather(projected, plan["tail_index"]))`？

原因无法绕开：**C2 是有损加权归约（`softmax(score)` 对 `latent` 加权求和并降精度到 BF16），压缩后根本不可逆推回原始 FP32 `(score, latent)`**。一旦某条序列在当前 chunk 末尾留下半个未满组（需要和下一 chunk 首 token 配对），或者后续需要回退重算（受 `DEEPINFER_MAX_BACKTRACKING_TOKENS` 约束），每张卡的 `state_cache` 都必须保有每条请求末尾最长：

$$\text{tail\_size} = \text{prefill\_backtracking} + C - 1$$

个 token 的原始 FP32 `(score, latent)` 尾巴（每 token 仍占满 `8 × dim` 字节）。

更微妙的是 `state_cache` 的**读写并发安全**：同一批内某条请求的前缀半组需要读**旧 `state_cache`**（上一 chunk 留下的尾巴）才能完成本轮压缩，而本轮新算出的尾巴又要写进**同一个 `state_block_idx` 槽位**。如果像单卡那样在一个 kernel 里又读旧状态又写新状态，就会触发经典的 **WAR（读后写）竞态**。因此 `cp_compress.py` 把 `compress_and_update_state_prefill` 硬拆成两阶段：
1. **`stage = "compute"`**：只读旧 `state_cache`，算出本地完整组的 BF16 KV，绝不改写状态；
2. 并发 `all_gather` 主干 BF16 KV 与 FP32 尾巴，等两者就绪并 `gather` 还原；
3. **`stage = "store"`**：只把拼齐的 FP32 尾巴写回 `state_cache`（复用 `out = local` 不覆写 KV 输出）。[^10]

### 3. 量化账本与退化反转：理论倒亏 `1.125×`，固定定长 `all_gather` 更会放大至 `8.125×`

现在把固定参数代入算一遍账：**`CP = 8`，`dim = 512`（故原始 FP32 每 token `8d = 4096 B`，压缩后均摊每 token `d = 512 B`），`C = 2`，`prefill_backtracking = 6 ⇒ tail_size = 7`**。

特别值得留心源码里的一个实现细节（`attn.py` L408–412 与 `cp_compress_plan.py` L105–106）：为了避免不定长 `all_gatherv` 引入主机同步、继续复用定长 `BucketBuffer.all_gather`，**每个 CP rank 都会发送一整份长度为 `tail_count` 的全批尾巴包（非属主行填零），收端再按 `owners * tail_count + ordinal` 挑出有效行**。因此我们同时核算“理想仅属主发尾巴（下界）”与“源码定长 `all_gather`（实际）”两笔账：

| 负载形态（`CP=8, dim=512, C=2, tail_size=7`） | 旧全量总汇集量 | 新主干 BF16 | 新 FP32 尾巴（有效载荷 / 实际 8 卡定长汇集） | 总流量对比（理想下界 / 实际定长） |
| :--- | ---: | ---: | ---: | :--- |
| **长序列**：`1 × q=8192`（`tail_count = 7`） | `32.0 MiB` | `4.0 MiB` | `28 KiB` / `224 KiB` | `4.03 MiB`（省 `87.4%`）/ `4.22 MiB`（**省 `86.8%`**） |
| **短请求凑批**：`1024 × q=4`（`total_q = 4096, tail_count = 4096`） | `16.0 MiB` | `2.0 MiB` | `16.0 MiB` / `128.0 MiB` | `18.0 MiB`（**`1.125×`，倒亏 `12.5%`**）/ `130.0 MiB`（**`8.125×`**） |

这组对照直接给出两条硬边界：
- **哪怕是理想零冗余实现，短请求凑批也会本质倒亏**：记总 token 数为 $Q_{\text{tot}}$，总尾巴数为 $T = \sum_i \min(q_i, \text{tail\_size})$。理想仅属主发送的总字节比为 $\frac{1}{8} + \frac{T}{Q_{\text{tot}}}$；当所有请求短于 `tail_size`（$T = Q_{\text{tot}}$）时，全员同时进主干和尾巴，总流量必达 **`1.125×`**（多传一整份 `1/8` 主干！）。
- **在源码定长 `all_gather` 实现下，盈亏拐点会进一步抬高 `CP` 倍**：实际总汇集流量比为 $\frac{1}{8} + \text{CP}\cdot\frac{T}{Q_{\text{tot}}}$。令其等于 `1`（取所有请求 $q \ge \text{tail\_size}$ 时的均值 $\bar{q}$），盈亏平衡点在：

$$\bar{q}_{\text{breakeven}} = \frac{8}{7} \cdot \text{CP} \cdot \text{tail\_size}$$

代入 `CP = 8, tail_size = 7`，**只要批次平均序列长度跌破 `64` token，实际通信量就已经反超旧方案**！结论再清楚不过：**CP 本地先压再广播只适合长上下文 Prefill；严禁把 CP 开在海量极短请求凑批上**（也与仓库 Q&A 里“生产端小序列不用 CP”的结论严丝合缝）。

---

## 四、双平台设备化 EPLB 与昇腾 950DT SHMEM UDMA（附同步换显存与 MFU 口径核销）

中篇在分析 `a679bb86` 时指出，当时 `EPLB` 在昇腾侧尚未补齐。12/01 更新交出了一套完整、双平台对齐且高度设备化的 EPLB 闭环——从热点记账、策略求解到权重搬运，尽量把主机从热路径里摘干净。[^11]

### 1. 设备化 EPLB 闭环：为什么按“步峰值之和”贪心，故意拒绝均值均衡？

整条 EPLB 闭环拆成三拍：
1. **单核热点记账**：`update_eplb_step` 用单个 TileLang 核把本步 `expert_count` 写进环形窗口 `_expert_count_window`、汇总层总 token 进 `_local_tokens_per_step` 并原地清零 `expert_count`；Decode 时挂在最后一个 MoE 层末尾**直接捕进主模型 CUDA Graph**，且预热/捕获/测速期间用 `preserve_statistics()` 快照隔离防止污染统计。[^11]
2. **按层跨 EP rank 分片归约与并行求解**：到达重排周期时（首次重排故意提前到 `1/4` 周期，尽早纠正冷启动偏斜），`_aggregate_local_history` 逐层 `reduce` 到 `owner = layer % ep_size`，**每张卡全程只复用 1 层 `[H, E]` 归约暂存区**，避免构造庞大的 `[H, L, E]` 全局张量；各卡只求解自己分到的层，打成定长 padding 拼包一次 `all_gather_into_tensor` 再转置还原全局层序。[^11]
3. **两阶段多步峰值总和贪心（CUDA/Ascend 双栈 TileLang）**：
   - **Stage 1（`eplb_replicate`）**：逐个追加冗余副本，每次选能使 $\sum_{t} \max_{e} (\text{tokens}_{t,e} / c_e)$ 降幅最大的逻辑专家；
   - **Stage 2（`eplb_batch_greedy`）**：把所有物理副本按历史总负载降序排列，逐个尝试放入尚未满容的 rank，选取最小化**各步最慢卡之和**的目标：

$$\min \sum_{t=1}^{H} \max_{r \in \text{EP}} \sum_{p \in \mathcal{P}_r} v_{p, t}$$

为什么不直接按“历史总均值”贪心？看一个 **3 专家 × 2 卡（每卡容量 `2` 槽）× 2 步** 的手算反例，立刻一清二楚：

- 设历史负载为 `E0 = [120, 40]`（总 `160`）、`E1 = [20, 80]`（总 `100`）、`E2 = [40, 20]`（总 `60`）。
- **Stage 1（`3 → 4` 物理槽）**：初始步峰之和 `120 + 80 = 200`。复制 `E0` 后，步 0 峰降为 `max(60, 20, 40) = 60`、步 1 峰 `80`，和骤降至 `140`（复制 `E1` 仅降至 `160`，复制 `E2` 仍 `200`）。得到 4 个物理副本，按总负载降序为：`E1 = [20, 80]`（`100`）、`E0_a = [60, 20]`（`80`）、`E0_b = [60, 20]`（`80`）、`E2 = [40, 20]`（`60`）。
- **Stage 2 逐个放入 `R0 / R1`**：
  - 放 `E1` 到 `R0`：`R0 = [20, 80]`，`R1 = [0, 0]`；
  - 放 `E0_a` 到 `R1`（峰和 `60 + 80 = 140 < 180`）：`R0 = [20, 80]`（总 `100`），`R1 = [60, 20]`（总 `80`）；
  - **关键分叉——放 `E0_b = [60, 20]`**：
    - **若按总均值贪心**：看到 `R1` 更轻（`80 < 100`），就会把 `E0_b` 堆到 `R1`，再把 `E2` 塞给 `R0`。结果 `R0 = {E1, E2} → [60, 100]`（总 `160`），`R1 = {E0_a, E0_b} → [120, 40]`（总 `160`）——**均值看“完美 1:1”，但每步同步木桶短板之和高达 `120 + 100 = 220`！**
    - **DeepInfer 步峰之和贪心**：试放 `R0` 得 `[80, 100]` vs `[60, 20]`（峰和 `80 + 100 = 180`），试放 `R1` 得 `[20, 80]` vs `[120, 40]`（峰和 `120 + 80 = 200`），**果断把 `E0_b` 放进更重的 `R0` 拆开同峰副本**！最后 `E2` 进 `R1`，终态 `R0 = [80, 100]`（总 `180`）、`R1 = [100, 40]`（总 `140`），**故意牺牲均值对称性，把步同步木桶之和压到 `100 + 100 = 200`（直降 `9.1%`）**！

源码里还藏着一处极地道的跨平台细节：`policy.py` L82–91 构造逆映射 `logical_to_physical_map` 时，故意写成 `indices.to(torch.float32).argsort(-1)`——**用 FP32 排序避开昇腾 NPU 上 `int64 argsort` 回退 AI CPU 的性能陷阱**（物理槽位数远小于 FP32 精确整数上界 $(2^{24}) = 16{,}777{,}216$，零精度损失）。[^11]

### 2. 单层复用镜像三段搬运、双栅栏与昇腾 SHMEM UDMA

拿到新映射后，怎么在几乎不增加显存的前提下把几十层专家权重原地搬完？单机域内（GPU NVLink / 昇腾 SHMEM 域）的 `expert_model_parallel_shuffle_inplace_intranode` 给出了教科书级的 **1 层复用镜像三段搬运 + 双全组同步栅栏**：[^12]

![EPLB 单层复用镜像双栅栏时序与 GPU IPC / 昇腾 SHMEM UDMA 对照](eplb-mirror-udma-topology.svg)

*图 2：左：单层复用镜像的纵向跨卡时序图与两道不可省略的全组同步栅栏（栅栏 1 防 RAW，栅栏 2 防 WAR）。右：同接口下 NVIDIA GPU `symm_mem` IPC 与 Ascend 950DT ACLSHMEM UDMA 的单边读取与 QP 拓扑对照。*

1. **三段搬运的正确性不变量**：
   - **第 1 步（快照 + 栅栏 1）**：每卡把本层 `weights` 拷进只占 `1/L` 显存的 `mirror`，随后全组 `sync`——**栅栏 1 防 RAW（写后读）**，保证远端不会读到只写了一半的镜像；
   - **第 2 步（远端读取与卡内拷贝重叠）**：缺失的热点专家即便在本卡占多个目标槽，也**只跨卡拉 1 次到代表槽**（`_first_slot_per_expert` + `_paired_sender` 均分发送压力）；与此同时，本卡内部可满足的槽位迁移（`intra_copies`）**全部从只读的 `mirror[src]` 往 `weight[dst]` 拷贝**，彻底杜绝卡内环状置换（如 `槽 0 ↔ 槽 1`）原地互相抹除；
   - **第 3 步（本地补齐 + 栅栏 2）**：等远端读取 `wait()` 完成后，`local_fills` 把同卡热点专家的其余重复槽位从代表槽就地复制补齐，最后再过全组 `sync`——**栅栏 2 防 WAR（读后写）**，防止快卡率先冲进第 `l + 1` 层覆写自己的 `mirror` 时，慢卡还在读它第 `l` 层的镜像！
2. **昇腾 950DT SHMEM UDMA 的三处硬件适配（`csrc/eplb/asc/udma_copy.{cpp,asc}`）**：
   - **独立堆 VA 偏移寻址**：ACLSHMEM 下各 NPU rank 的对称堆虚拟地址可以互不相同，无法像 GPU `symm_mem` 那样直接拿本进程映射指针拷贝。因此 Host 侧先将目标地址、本地镜像源地址和字节数按 `peer` 分组、**按块大小降序排列**（防大块落尾拖长尾）打包成紧凑 SoA 描述符表（上限 `8192` 项），设备核内通过 `offset = src - local_heap` 叠加 `remote_heap + offset` 发起单边 `aclshmemi_udma_read`，并在每个 block 尾部执行 `aclshmemx_udma_qp_quiet`；
   - **专用远端流 + 流内设备栅栏**：`NpuUdmaShuffleOps` 用独立的 `_remote_stream` 发射 UDMA GET，使其与主计算流上的 `intra_copies` 真正重叠，并用流内设备级 `aclshmemx_barrier_all_on_stream` 替代主机侧全组同步；
   - **QP 拓扑自适应切换**：单机 `peer_count <= 8` 时每 peer 开 **`4` 个 QP**（QP 0 走 `NET_LAYER_0`、QP 1–3 走 `NET_LAYER_1`，每 `14` 条描述符切一片）打满直连 Mesh 并发；跨机 `peer_count > 8` 时果断收窄至 **`1` 个 CLOS QP**，转而依靠多 peer 并行打满带宽、避免多 QP 争抢队列与包碎片。[^12]

### 3. 呼应中篇的显存账：NPU YOCO Compact Prefill 用“同步换显存”

中篇第 5.3 节曾算过一笔硬账：MoE Dispatch 若为省 CPU 同步而设 `do_cpu_sync = False`，接收端 `recv_x` 就必须按所有 $P$ 张卡 token 全砸到本卡的最坏上界预分配，造成约 $P$ 倍显存膨胀。

12/01 更新在 `mlp.py` L484–486 里直接把这笔账写成了跨平台分支代码：

```python
# NPU prefill sizes dispatch from the actual received tokens to avoid compact-path OOM.
# GPU compact keeps CPU synchronization disabled to avoid a CPU bottleneck.
do_cpu_sync=input_metadata.is_prompt and (not PLATFORM.is_gpu or envs.DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE != "compact"),
```

- **Decode 阶段**：单卡 batch 很小，$P$ 倍最坏上界在可承受范围内，因此 GPU 与 NPU 统一保持 `do_cpu_sync = False`；
- **Prefill 阶段（YOCO `compact` 模式）**：GPU 显存余量与分配特性允许关掉同步保主机不卡顿；而 NPU 侧**强制拉回 `do_cpu_sync = True`**，宁可付一次微小的 Prefill CPU 同步延迟按实际接收量精确分配 `recv_x`，也绝不让大 batch × $P$ 倍预分配在 950DT 上直接撞 OOM。[^13]

### 4. 顺带核销一笔旧账：MFU 真实物理 FLOPs 口径改革

顺着 12/01 的改动往 `csrc/engine/flops_estimator.hpp` 看一眼，还有一项容易被基准测试者忽略的“会计改革”：新版彻底废除了旧版中按精度折算的 FP8 等效加权系数，统一改按**主模型真实物理 FLOPs** 计账——每次乘加严格计为 `2` FLOPs，各精度权重全为 `1`，在采样准备期喂入 ZOS 修正后的真实 `q/k` 长度，同时保留两条明确口径：**被拒的投机验证行计入目标模型工作量，而 DFlash 草稿模型属于加速开销、不计入主模型 MFU**。[^14]

这意味着在跨版本对比性能日志时，**12/01 前后的 MFU 数字不再同口径，绝不能直接横向相减宣称算力利用率涨跌**——性能对比必须冻结在真实吞吐（tok/s）与延迟（TTFT / TPOT）上。

---

## 五、收束：四道热路径边界总表与三部曲终章

把 12/01 更新里的四块核心工程决策，沿用中篇的体例压成一张可直接在设计评审里对照查验的总表：

| 专题边界 | 核心系统 / 硬件约束 | 源码采用的工程决策 | 付出的代价 / 隐患 | **明确拒绝**的伪优化反例 |
| :--- | :--- | :--- | :--- | :--- |
| **目标采样单图 + UVA** | 词表 logits 峰值百 MiB 级；小载荷瓶颈在提交/排队延迟而非 PCIe 带宽；Graph 只捕指针不快照内容 | Main / Sampling / DFlash 同流共享 Graph 临时池（新增常驻 `0`）；图外单核展平 + 中性 pad；UVA 按活跃行直读 bitmask、直写标量输出；`replay_done` 录在图外 | 必须严守双向事件栅栏；`MappedHostMemoryTensor` 仅限 launcher 边界，禁参与通用 Tensor 运算 | 对几十 MiB 多模态特征或反复重读张量套用 UVA（PCIe `~55 GB/s` vs HBM `~8 TB/s` 撞墙）；未等图外事件就覆写 bitmask |
| **运行时四块去气泡** | ZOS 下首 token 留设备；驱动致 H2D 不走 `cuMemcpyBatchAsync`；单机广播与大 KV 页表税 | Prefill 末块免长度修正核但留 D2D gather、abort 前必 flush；`<=64 KiB` CPU 聚包、大块直传；无锁 SPMC 环（`max_step = buf/2`）；Buddy 块 + 昇腾 `1G` 大页 | SPMC 自旋无存活检测，`unlink` 后不可单点热重连；H2D 聚包消耗 CPU `memcpy` | 把几十 MiB 图像塞进 H2D 暂存区聚包；把无存活检测的 SPMC 自旋环照搬到需单点热重连的集群 |
| **CP 下 C2 本地先压** | C2 压成 BF16 不可逆推原始 FP32；同槽读写 `state_cache` 有 WAR 竞态；定长 `all_gather` 须全员等宽 | 组对齐本地先压把主干压至 `1/8` + 设备侧规划核；并发补传 `tail_size` FP32 尾巴；`compute` / `store` 两阶段拆开防 WAR | 尾巴占整份 `8d` 原始宽度；定长 `all_gather` 将尾巴再放大 `CP` 倍（`CP=8, tail=7` 盈亏线在 $\bar{q}=64$） | 在海量极短请求凑批（如 `1024 × q=4`）上强开 CP 本地先压（理想已倒亏 `1.125×`，实际定长达 `8.125×`） |
| **设备化 EPLB + 950DT UDMA** | 同步 MoE 受各步最慢卡木桶制约；单层镜像复用有 RAW/WAR 风险；NPU 堆 VA 独立且有 $P$ 倍显存墙 | 单核记账进图 + 按层分片归约 + 步峰之和双栈 TileLang 贪心（逆映射 FP32 排序避 AI CPU）；1 层镜像双栅栏 + 代表槽单次拉取；950DT 偏移寻址 UDMA + `4/1` QP 拓扑切换；NPU YOCO Prefill 开 `do_cpu_sync` | 引入每层两道全组栅栏；NPU Prefill 付微小同步税换安全显存；权重须严格连续无槽位 padding | 按历史总均值贪心把同峰副本堆到同卡；删掉第 2 道栅栏以为“本卡写完就能进下层”；跨机硬开多 QP 引发队列争抢；把新旧 MFU 口径直接混比 |

写到这里，DeepInfer 三部曲正好合拢成一个完整的系统闭环：
- **上篇**解决的是**时间与语义秩序**：状态为什么留、工作何时能提前、一致性契约划在哪里；
- **中篇**解决的是**硬件物理现实**：换到 Ascend 950DT 拆轨架构后，容量、对齐、通道与布局接缝如何重写每个算子；
- **下篇**解决的是**端到端热路径与反转边界**：哪怕一项优化在纸面上能省 `87.5%` 流量、把百 MiB 峰值归零或砍掉全部主机同步，**只要它依赖的负载分布、带宽量级、容错模型或显存余量发生偏移，收益就会在一瞬间翻转为倒亏甚至正确性事故**。

真正成熟的推理系统工程，从来不是把所有“高级技巧”全打开，而是给每一项优化都配上一张写清**适用区间、护栏成本与明确退出条件**的账本。

---

## 附录：固定版本源码引用

以下链接均固定至 `DeepInfer@700814822b63fd04b73146b7deb346380cd90351`（2026-12-01 更新快照），不随 `main` 分支漂移。

[^1]: 官方发布说明与生产部署口径：[README 新特性与硬件/软件前提](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/README.md#L33-L63)、[部署 Q&A 错峰收益与单集群日吞吐说明](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/doc/inference_deployment_qa.md#L17)（仅作官方文档引用，非本文复现）。
[^2]: Decode 目标采样单图捕获、三图共享内存池与图外 `replay_done` 双向栅栏：[TargetSamplingCudaGraphRunner](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/target_sampling_cuda_graph_runner.py#L33-L132)、[ModelRunner 三图共享池挂载](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/model_runner.py#L551-L603)、[TargetSamplingOutput 与 decode_forward 主流程](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/target_sampling.py#L67-L159)。
[^3]: 图外融合元数据展开、Top-K 重映射与末核双轨分流：[prepare_verification_input](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/prepare_verification_input.py#L34-L99)、[process_sampling](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/sampler_utils.py#L122-L196)、[remap_draft_topk、get_accept_result 与 finalize_sampling](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/sampler.py#L70-L455)。
[^4]: 结构化输出 pinned 缓冲同步与按行短路跳过 PCIe：[SoMaskBuffer](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/structure_output/mask.py#L18-L163)、[apply_token_bitmask 接口](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/structure_output.py#L13-L43)、[CUDA 实现行短路与按需写 `-inf`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cuda/structure_output.py#L32-L42)。
[^5]: UVA launcher 边界伪装：`device` 属性覆写与生命周期禁令见 [MappedHostMemoryTensor](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/mapped_host_memory.py#L12-L50)。
[^6]: Prefill + Decode 全阶段 ZOS、末 chunk 免 GPU 长度修正核与 abort 前强制 flush：[Worker._correct_seqlens_qk](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/worker.py#L188-L264)、[Scheduler::abort_sequence 与 _schedule_zos_prologue](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L155-L161)（及 [L925-L956](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp#L925-L956)）、[Prefill ZOS 回归用例](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/tests/engine/test_prefill_zos.py#L54-L106)。
[^7]: `64 KiB` 分层 H2D 聚包与 CUDA 13 `cuMemcpyBatchAsync` 的 D2D 限定路径：[copy_streams.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/copy_streams.cpp#L24-L146)、[copy_streams.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/copy_streams.py#L14-L72)、[cuda_utils.cpp::MemcpyBatch::submit](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/cuda_utils.cpp#L94-L128)。
[^8]: C++ 无锁 SPMC 共享内存环（内存序、半环步长与容错边界）：[shm_broadcast.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/shm_broadcast.cpp#L21-L247)、[MessageQueue 跨进程握手与 `unlink`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/distributed/shm_broadcast.py#L30-L104)。
[^9]: Buddy 连续块分配器与昇腾 `1 GiB` 大页 KV / `2 MiB` IPC 校验：[block_allocator.cpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/block_allocator.cpp#L60-L199)、[asc_utils.cpp::alloc_tensor 与 IPC 导出](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/asc_utils.cpp#L32-L103)、[CacheEngine 仅对非 profiling KV 传 `is_kvcache=True`](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/worker/cache_engine.py#L884-L886)。
[^10]: CP 下 C2 本地压缩、定长尾巴广播账本与两阶段防 WAR 竞态：[cp_compress.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/cp_compress.py#L15-L94)、[cp_compress_plan.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/cp_compress_plan.py#L10-L109)、[compress.py 两阶段接口](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/compress.py#L22-L96)、[V4Attention.get_max_ag_bytes_per_rank 对全批零填充尾巴的显式计账](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L395-L415)。
[^11]: 设备化 EPLB 闭环、按层分片归约与双栈步峰之和贪心：[eplb/__init__.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/__init__.py#L116-L292)、[update_eplb_step.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/update_eplb_step.py#L11-L59)、[policy.py（含逆映射 FP32 排序避 NPU AI CPU）](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/policy.py#L15-L125)、[eplb_schedule.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/eplb_schedule.py#L10-L178)。
[^12]: 单层复用镜像三段搬运双栅栏、GPU IPC 与昇腾 SHMEM UDMA 拓扑切换：[shuffle.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle.py#L77-L165)、[shuffle_ops.py](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/eplb/shuffle_ops.py#L59-L224)、[udma_copy.cpp（4/1 QP 拓扑切换与降序 SoA 描述符）](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.cpp#L52-L227)、[udma_copy.asc（独立堆 VA 偏移寻址与 qp_quiet）](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/eplb/asc/udma_copy.asc#L18-L56)。
[^13]: NPU YOCO compact Prefill 强制开启 `do_cpu_sync=True` 防 $P$ 倍显存预分配 OOM：[DeepseekMoE.dispatch](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/mlp.py#L463-L491)。
[^14]: MFU 真实物理 FLOPs 口径改革：[flops_estimator.hpp](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/flops_estimator.hpp#L13-L35)。
