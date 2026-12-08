+++
title = '从 GPU 换到 Ascend 950DT：从 DeepInfer 四组算子看 NPU 优化的硬件约束与跨平台取舍'
date = 2026-11-23
draft = false
summary = '承接 DeepInfer 上篇，锚定 Ascend 950DT 源码对读 ZOS、FlashMLA、DeepGEMM 与 DeepEP 四组算子：厘清 1C2V 双轨存储、UB 32B 对齐、L0C 限制、MXFP8 布局接缝税与同流 URMA 重叠边界，并总结三条跨平台评审铁律。'
tags = ['LLM 推理', 'Ascend NPU', 'DeepInfer', 'FlashMLA', 'DeepGEMM', 'DeepEP', '算子优化']
showReadingTime = true
showTableOfContents = true
+++

{{< katex >}}

> 本文承接上篇 [《推理引擎的三本账：从 DeepInfer 看状态、时间与确定性》](/notes/llm-inference/deepinfer-three-ledgers/)，从引擎调度层下沉到 NPU 算子与通信层。
>
> **源码与验证边界**：全文分析固定在四组公开仓库快照——[`DeepInfer@a679bb86`](https://github.com/deepseek-ai/DeepInfer/tree/a679bb86ce36e883a98a97733492b686e5b9a08e)、[`FlashMLA@2e5429fc`](https://github.com/deepseek-ai/FlashMLA/tree/2e5429fc5653bab6e081f09477126f731882a6a9)、[`DeepGEMM-Ascend@3a353262`](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/3a35326271b069b8b5bf1a754435acd6cc91575b) 与 [`DeepEP-Ascend@3b25377d`](https://github.com/deepseek-ai/DeepEP-Ascend/tree/3b25377d04b24fc6154698ded78a2bcb2c59afff)。所有容量与周期数字均锚定 **Ascend 950DT**，不可自动泛化至 `910B / 910C` 等其他代际；本文为源码核验与纸面容量/周期估算，**不含自主 NPU 硬件实测**。文中引用的吞吐与带宽数字均来自仓库文档在特定单算子基准（如冷 L2、16K 大包或非公开 PoC HDK）下的报告，不等同于商用端到端（E2E）验收。
>
> **2026-12-01（[`70081482`](https://github.com/deepseek-ai/DeepInfer/tree/700814822b63fd04b73146b7deb346380cd90351)）主线演进注脚**：正文保留原锚定快照与硬件约束推演不变，后续主线对昇腾 950DT 的演进包括——① 软件底座升至 CANN 9.3 + `torch-npu 2.13.0` + `aarch64` 宿主机，补齐融合注意力（含 `head128`）、FP8 einsum 输出、Mega Gate / Mega-MHC、原生 `DeepSelect`、`1 GiB` 大页 KV 分配与 SHMEM UDMA EPLB 搬运；② 直接印证本文第 5.3 节算出的 $P$ 倍显存膨胀账：12/01 在 YOCO `compact` Prefill 路径上专门为 NPU 强制开启 `do_cpu_sync = True`，以微小同步延迟规避大 batch 预分配 OOM。完整拆解见收官下篇 [《把尾巴税、跨卡通信与权重重排压进热路径：从 DeepInfer 12/01 更新看推理系统的四道边界》](/notes/llm-inference/deepinfer-tail-cp-eplb-hotpath/)。

把一套成熟的 GPU 推理算子栈搬到昇腾 NPU 上，最容易踩的坑不是“语法不熟”，而是**把 GPU SM 的默认直觉当成了普适物理规律**。

读完 DeepInfer 在 Ascend 950DT 上的四组代表性实现后，有三个现象最反直觉：

1. **放得下却故意不放**：在 `FlashMLA` 里，`h_q = 64, d_v = 512` 的 FP32 输出累加器只占 `128 KiB`，明明塞得进 `256 KiB` 的 `L0C`，源码却执意把它常驻在两个向量核的 `UB` 里，甚至不惜引入跨核同步和 `skip-scale`。
2. **省核反倒卡死主计算**：在 `DeepGEMM-Ascend` 里，纯 Cube 直写显存的 `1C0V kDirectStore` 看起来能“省出全部向量核”，源码却对多波次 GEMM 默认启用 `1C2V`，专门拉来两个向量核只为借走它们的 `512 KiB UB`。
3. **同名 API 兼容，接缝处照样翻车**：`DeepGEMM-Ascend` 与 `DeepEP-Ascend` 对外几乎保持了 NVIDIA 版的接口名，但 MXFP8 scale 的物理主序要求与通信默认输出错位，在 Decode 小 batch（单次 GEMM 仅 `10–55 us`）下，接缝处多出的一次转置拷贝就足以吃掉大片计算红利。

这三件事背后都不是“作者偏好”，而是同一个底层原因：**矩阵核与向量核物理拆轨之后，片上存储容量、搬运通道带宽与指令顺序约束全部重写了**。下面顺着“硬件最小模型 → 小算子 → Attention → GEMM → MoE 通信”五步，把每项优化成立的硬件前提和**绝对不该照搬的反例**一笔笔对清。

---

## 一、Ascend 950DT 最小硬件模型：与 GPU SM 的四处根本错位

在 GPU 上，一个 SM 里 Tensor Core 与 CUDA Core 共享同一个寄存器文件和同一块 Shared Memory，指令停顿靠几十个驻留 Warp 硬件零开销切换掩盖。到了 Ascend 950DT（全芯片 `32` 个 AI Core），物理拓扑完全换了一套逻辑：每个 AI Core 拆成 **`1` 个矩阵核 `AIC`（Cube Core）+ `2` 个向量/标量核 `AIV`（Vector Core）**，即 `1C2V`（全芯片 `32 AIC + 64 AIV`）。

两条轨道各自拥有物理隔离的片上 SRAM，且只能通过**四条专用异步搬运引擎**对话：

| 轨道 / 引擎 | 硬件位置与容量（950DT 单核） | 核心职责与硬边界 |
| :--- | :--- | :--- |
| **`AIC` 矩阵轨** | `L1` (`512 KiB`) → `L0A` (`64 KiB`) + `L0B` (`64 KiB`) → `L0C` (`256 KiB` FP32) | 只做 `NZ` 分形矩阵乘累加（MMAD）；**`L0C` 不支持原地按行乘标量**；`AIV` 无法直接读写 `L1/L0` |
| **`2 × AIV` 向量轨** | 每核私有 **`UB`** (`256 KiB`，双核合计 `512 KiB`，全芯片 `16 MiB`) | 执行 softmax、反量化、手动 `ND2NZ` 与 `int32` 下标/分支；小算子里常见的 `32 B` / `32 KiB` 只是局部缓冲切片，不是硬件 `UB` 总容量 |
| **`MTE2` (`PIPE_MTE2`)** | 唯一入片通道：`GM → L1` 或 `GM → UB` | 源和目的同时连续时可在 `GM → L1` 随路完成 `ND → NZ`；单 AIV 在途发射队列深度有限（950DT 为 `16`） |
| **`MTE1` (`PIPE_MTE1`)** | `AIC` 内部：`L1 → L0A / L0B` | 给矩阵阵列喂数；数据矩阵 `MN-major` 可在此硬件转置，但 MXFP8/FP4 scale 指令**无硬件转置** |
| **`FixPipe` (`PIPE_FIX`)** | `L0C` 唯一出口：`L0C → GM` 或 `L0C → AIV UB` | 可随路降精度与 `NZ → ND`，但不支持向量 bias 加法或 BF16 原子加 |
| **`MTE3` (`PIPE_MTE3`)** | `UB` 唯一出口：`UB → GM` 或 `UB → AIC L1` | 负责把向量结果写回显存，或把 softmax 权重 $S$ / 转好 `NZ` 的稀疏 KV 喂回 `Cube` |

![Ascend 950DT 1C2V 双轨片上存储与四条硬件搬运通道](ascend-1c2v-datapaths.svg)

*图 1：Ascend 950DT 单个 AI Core 内的双轨存储与四条搬运通路。牢记两条硬红线：`L0C` 不能原地做按行 rescale，且不存在 `UB → L0C` 直写通道。*

在读具体算子源码前，必须先卸掉两条 GPU 习惯：

1. **`UB` `32 B` 是对齐硬门槛，`BIU` 只做源目双连续合并**：GPU 上访存不对齐往往只是合并度下降、带宽打折；在昇腾上，`UB` 地址与对齐版 DMA 要求最小 `32 Bytes` 硬对齐，且总线接口单元（BIU）**只有在源地址和目的地址同时连续时才合并访存**。只要有一端跳步（例如把连续 token 按 `L1 NZ` 的 stride 跳写），带宽就会断崖式下跌。
2. **多 `PIPE` 并行，但单 `PIPE` 严格顺序（In-Order）**：`MTE2`、`MTE1`、`PIPE_M`、`PIPE_V`、`FixPipe`、`MTE3` 之间靠显式事件握手并行；但同一条 `PIPE` 队首一旦因 `wait` 卡住，整条管线后续全部指令都会原地堵死，**没有 GPU 多 Warp 切换可以帮你绕过去**。

---

## 二、小算子双平台对读：`compute_seqlens_k_zos` 为何故意不让随机查表进 UB？

理解跨平台差异最好的切入口，不是几千行的 GEMM，而是只有几十行的元数据更新算子 `compute_seqlens_k_zos`（位于 `DeepInfer` 的 `tilelang_ops/{cuda,asc}/compute_seqlens_k_zos.py`）。

它的数学契约在双平台完全一致（全部 `int32` 原地更新）：

$$
\begin{aligned}
\text{seqlens\_k}[i] \mathrel{+}=\;& \text{seqlens\_q}[i] \\
&+ \mathbb{I}(\text{remap}[i] = j \ne -1)\cdot\bigl(\text{prev\_num\_accepted\_tokens}[j] - \text{nextn}\bigr)
\end{aligned}
$$

设老请求占比为 $\rho \in [0, 1]$，每个请求无论怎么实现，逻辑最小流量都是读 `seqlens_k / seqlens_q / remap`（`12 B`）+ 写 `seqlens_k`（`4 B`）+ 老请求读 1 个 `prev`（$4\rho\,\text{B}$），合计 $(16 + 4\rho)\,\text{Bytes/req}$。这是一个典型的微秒级延迟敏感小算子，但 CUDA 版和 Ascend 版的写法截然不同：

| 维度 | CUDA 版（`cuda/compute_seqlens_k_zos.py`） | Ascend 版（`asc/compute_seqlens_k_zos.py`） |
| :--- | :--- | :--- |
| **执行核与并发** | `ceildiv(n_seq, 128) × 128` SIMT 线程 | 纯 `AIV` 核 + `T.Persistent` 持久领块 `[blk_start, blk_start + blk_len)` |
| **片上缓冲** | `0 B` Shared Memory，寄存器直读直写 `GM` | `BR = ALIGN_I32 = 32 / 4 = 8`，`sk_ub / sq_ub / remap_ub` × `4` 阶段流水，单核仅占 `384 Bytes` |
| **延迟隐藏** | `T.pdl_sync()` 跨核首尾重叠 | `num_stages = 4` 多版本流水（`MTE2` 预取 / `SimtVF` 计算 / `MTE3` 写回重叠） |
| **随机 gather 表** | `if prev_idx != -1:` 内标量读 `GM` | **刻意不进 `UB`**：关向量化，在 `if prev != -1:` 内直接标量读 `GM` |

为什么前三个规则数组乖乖按 `BR = 8`（恰好踩准 `32 B` 对齐线）走 4 级 DMA 进 `UB`，偏偏把 `prev_num_accepted_tokens` 留在 `GM` 里标量读取？答案就在上一节的 `32 B` 与 `BIU` 约束里：
- `remap[i]` 是乱序下标，每个元素只有 `4 B`，如果强行按单元素走 DMA 搬进 `UB`，直接撞上 `32 B` 对齐门槛和非连续访存惩罚；
- 如果图省事把整张 `prev_num_accepted_tokens` 表全量搬进 `UB`，遇到全批都是新请求（`remap` 全为 `-1`）或小批量长历史表时，又会白白付出整表搬运冗余。

更值得写进单测清单的是两个极其隐蔽的**正确性边界**：

1. **冷启动空表（`fresh` 边界）**：服务第 1 步全批都是新请求，`remap` 全为 `-1`，此时 `prev_num_accepted_tokens` 可能是长度 `0` 的空张量。CUDA 和 Ascend 内核因为有显式 `if prev != -1:` 分支短路，根本不会解引用空表，能安全跑通；但单测里如果顺手写一行看似优雅的 PyTorch 参考函数 `torch.where(remap != -1, prev[remap.clamp(min=0)] - nextn, 0)`，会因为 Python/PyTorch 的**及早求值（eager evaluation）**先执行 `prev[0]` 直接触发 `IndexError` 崩溃——参考实现必须显式加 `numel() > 0` 守卫或布尔切片。
2. **尾块 `UB` 复用双保险（`tail` 边界）**：当 `n_seq = 10, BR = 8` 时，尾块 `blk_start = 8, blk_len = 2` 复用的是前序块用过的 8 槽 `UB` 缓冲。源码必须**同时**守住两道门：
   - **漏掉写回 DMA 的 `[:blk_len]` 截断**：整块 8 元素写回 `GM`，直接越界踩脏 `seqlens_k[10 : 16)` 共 `6` 个相邻内存槽；
   - **漏掉计算循环的 `if i < blk_len:` 掩码**：`UB` 槽 `[2..7]` 里残留着上一块留下的旧 `remap` 下标，循环会拿着脏下标随机标量读 `GM` 里的 `prev_num_accepted_tokens`，引发非法越界读。

---

## 三、FlashMLA Ascend：三条硬件约束如何锁死 `h_q = 64`、`1C2V` 与 `skip-scale`

进入 `FlashMLA`（昇腾 DSA 稀疏 Attention，锚定设计文档 `docs/20260930-ascend-prefill-deep-dive-zh.md` 与 `config.h / kernel_body.h / kv_cache_format.h`），硬件约束开始从“代码细节”变成“决定整个内核骨架的硬方程”。

### 1. 为什么非得 `h_q = 64` 且不能改 `1C1V`？

MLA 稀疏 Attention 中，同一个 AI Core 负责的 $h_q$ 个 query head 共享同一批选出的 $\text{topk}$ 个 KV token（头维度 $d = 512$，BF16 每元素 `2 B`）。在 Ascend 950DT（`32` AI Core、`1.65 GHz`、单 AIC 峰值 `4096 FMA/cycle`、L2 总带宽 `5 TB/s` 即单核约 `94.7 B/cycle`）上，算一笔纸面周期账：

$$T_{\text{cube}} = \frac{h_q \cdot \text{topk} \cdot 2d}{4096} = \frac{h_q \cdot \text{topk}}{4}\;\text{cycles}, \qquad T_{\text{L2}} = \frac{(2 h_q + \text{topk}) \cdot d \cdot 2\,\text{B}}{94.7\,\text{B/cycle}}$$

代入 $\text{topk} = 1024$ 立刻看出拐点：
- $h_q = 32$ 时，$T_{\text{cube}} = 8192 < T_{\text{L2}} \approx 11765$ 周期，卡死在 L2 带宽墙；
- 升到 **$h_q = 64$** 时，$T_{\text{cube}} = 16384 > T_{\text{L2}} \approx 12457$ 周期，终于跨入 Compute-bound；
- 但不能继续涨到 $h_q = 128$：因为 $128 \times 512 \times 4\,\text{B} = 256\,\text{KiB}$ 会直接吃满整块 `L0C`（且让 UB 压力翻倍），而微基准表明 `M = 64` 已经足以打满 Cube 吞吐，再加倍没有额外算力收益。

那能不能为了省一个向量核改成 `1C1V`？源码被**三条独立硬件约束同时锁死为 `1C2V`**（`MMA_M_PER_V = 32, B_TOPK = 64, B_TOPK_PER_V = 32`）：
1. **`MTE2` 队列深度上限**：单 AIV 最多 `16` 条在途 `MTE2` 请求，即便靠后文的 `gather2` 一条指令搬 `2` 个 token，单核一次也最多覆盖 `32` 个 token，凑不够 `B_TOPK = 64`；
2. **反量化带宽不足**：Decode 下单 AIV 把 FP8/FP4 KV 反量化成 BF16 喂不上 Cube 吞吐；
3. **`FixPipe` 导出带宽墙**：`1C1V` 下 FixPipe 仅 `128 B/cycle`，导出 $O$（`128 KiB`）与 $P$（`256 · B_TOPK` 字节）需 $1024 + 2 B_{\text{topk}}$ 周期，而 Cube 仅算 $16 B_{\text{topk}}$ 周期，要不卡在 FixPipe 就得让 $B_{\text{topk}} > 73.14$（取 `96` 或 `128`），反过来直接撑爆 `UB` 容量并堵死 `MTE2` 队列。

双 AIV 接手后，各管 `32` 行 query 与 `32` 个 KV token（恰好 `16` 条 `gather2` 踩满队列），同时把反量化、FixPipe 搬运、softmax 与 `UB` 累加器容量（各 `64 KiB`）全部平摊。

### 2. 为什么累加器放得进 `L0C` 却常驻 `UB`？以及 `skip-scale` 的两条红线

`h_q = 64, d_v = 512` 的 FP32 累加器只占 `128 KiB`，明明不到 `256 KiB L0C` 的一半，为什么不能留在 `L0C` 里直接算完？

原因就是图 1 标出的两条硬件红线：**`L0C` 不支持原地按行乘标量（online softmax 的 rescale），且没有 `UB → L0C` 直写通路**。如果先把 `O` 经 `FixPipe` 倒到 `UB` 乘完缩放系数，再想塞回 `L0C`，只能绕道 `UB → L1 → L0A/L0B` 乘一块 `64 × 64` 的 FP32 单位矩阵重走 Cube MMAD。为了保 FP32 精度还必须关掉 HF32（此时单核 FP32 算力仅 `256 FMA/cycle`），仅回写一次就要消耗：

$$\frac{64 \times 64 \times 512}{256} = 8192\;\text{cycles}$$

这相当于平白烧掉 **8 个正常 KV 块**的算力，完全不可接受。因此 `FlashMLA` 只能把主累加器常驻在双 AIV 的 `UB` 中，让 `L0C` 只暂存相邻两次 rescale 之间的局部和，并引入 **`skip-scale`** 滞后倒出：维护旧基准 `row_max_for_o`，只有当任意 head 的 $(\text{running\_max} - \text{row\_max\_for\_o})\cdot\text{sm\_scale} > \text{RESCALE\_THRESHOLD}$ 时，才触发 `L0C → UB` 倒出与清零。

这个设计有**两处极其致命的错误改法，在代码评审中必须直接否决**：

- **红线 1（单边 AIV 接收导致静默丢数）**：不能让 `AIV-0` 和 `AIV-1` 各自决定要不要接收 `L0C` 倒出。因为只要有一侧触发倒出，AIC 下一次 `asc_mmad` 就会**整块清零 64 行的 `L0C`**；如果另一侧未超阈值的 AIV 跳过接收，它在前序多个 `skip-scale` 块里攒在 `L0C` 的部分和会被 AIC 一把清零、静默丢失！因此两核必须通过共享标志位通知 AIC 与双 AIV **同步一致倒出与清零**（代价是强制引入了 `PIPE_V → PIPE_S` 同步）。
- **红线 2（随意放宽 `RESCALE_THRESHOLD` 触发上溢 `inf/NaN`）**：滞后基准期间，计算 $S = \exp(P - \text{row\_max\_for\_o})$ 时指数差最大可达阈值本身。FP8 路径锁死 `RESCALE_THRESHOLD = 6` 是因为 $e^6 \approx 403.4 < 448$（FP8 E4M3 最大值）；如果盲目放宽到 `100` 想少倒几次，$e^{100} \approx 2.7 \times 10^{43}$ 会直接撞穿 FP8 乃至 FP32 上界（$\approx 3.4 \times 10^{38}$），整块崩成 `+inf / NaN`。

最后，稀疏 KV 读入同样体现了 `BIU` 约束的威力：稀疏索引是按 token 粒度随机散落在 `GM` 里的，如果硬从 `GM` 按 `L1 NZ` 的 stride 跳写，会直接破坏 `BIU` 的源目双连续合并，让 L2 利用率暴跌。因此源码走三段中转：先 `GM → UB` 连续搬入（Decode 下把每个 token 的 `data` 和 `scale` 相邻排布，并用升序索引做 `gather2` 合并相邻地址，把 32 个 token 压进 16 条 `MTE2`）→ 在 `UB` 内用 SIMD VF 手动做 `ND → NZ`（输出缓冲故意多 pad `1` 行消除 UB bank conflict）→ 最后由 `MTE3` 整块连续搬进 `AIC L1`。

---

## 四、DeepGEMM-Ascend：多波写回反压、MXFP8 布局税与大小 M 分化

如果说 `FlashMLA` 展示了“怎么绕开 `L0C` 的限制”，那么 `DeepGEMM-Ascend`（锚定 `bf16_gemm.hpp`、`fp8_gemm.hpp`、`ascend/copy.hpp`、`epilogue.hpp`、`heuristics.hpp`、`transform_sf.hpp`）回答的是另外两个高频工程问题：**`1C0V` 什么时候绝不能用？以及为什么 API 兼容不等于性能无痛迁移？**

### 1. BF16 单路径与 `1C0V kDirectStore` 的禁用边界

`bf16_gemm.hpp` 用三级显式硬件事件管线解耦了 `GM → L1 (MTE2 nd2nz)`、`L1 → L0 (MTE1 双缓冲)` 与 `L0C (≥2 stage)` 的 `PIPE_M (mad)` + `FixPipe` 写出。到最后一步写回 `GM` 时，模板用 `__mix__(1, kDirectStore ? 0 : 2)` 切出两条路：

- **`1C0V kDirectStore`（FixPipe 直写 GM）**：省掉了两个 AIV 核的启动与跨核同步，但源码中的 `can_direct_store` 把它严格限制在 **Normal + Identity epilogue + 地址对齐 + 单波（`num_blocks <= 32`）或极小 `M`** 场景。
- **默认 `1C2V`（经双 AIV UB 写回）**：把完整 `L0C` tile 轮询发往两个 AIV 的多级 `UB`，再由 `MTE3` 写回 `GM`。

在评审中，如果有人提议把一个**多波次（如 `num_blocks = 128 > 32`）或带融合向量 bias / BF16 原子加**的 GEMM 改成 `1C0V kDirectStore` 以“腾出 AIV 核”，必须基于两条独立硬件理由**直接拒绝**：
1. **功能不支持**：`FixPipe` 直写通路不支持向量 bias 加法与 BF16 原子加等复杂 epilogue，必须进 `AIV UB` 完成；
2. **多波写回反压**：多波次下 `FixPipe` 直写 `GM` 一旦遭遇带宽反压，会直接顶住 `L0C` 释放，把 `AIC` 下一波的矩阵计算卡死；默认 `1C2V` 拉来两个 `AIV`，本质上是借走它们合计 `512 KiB` 的 `UB` 作为弹性写回缓冲，吸收 `GM` 写回波动。

### 2. API 兼容的假象：MXFP8 scale 为什么强制 `MN-major`？

很多人误以为昇腾是因为 `nd2nz` 硬件指令写死了单一主序，才对低精度 scale 如此挑剔。核验 `ascend/copy.hpp` 后会发现事实更精细：
- **数据矩阵 $A / B$ 其实同时支持 `K-major` 和 `MN-major`**：`GM → L1` 都走 `nd2nz`，遇到 `MN-major` 时在 `L1 → L0` 阶段由硬件指令 `asc_copy_l12l0a/b_transpose` 顺手转置；
- **真正卡脖子的是 MXFP8/MXFP4 的 scale factor（SF）硬件指令 `asc_copy_l12l0a/b_mx`**：它要求 `gran_k = 32`、沿 `K` 维每 2 个 `UE8M0` 打包为 1 个 `int16`（`ue8m0x2`，即每 `64` 个元素仅 `2 B`）、逻辑形状 `[..., MN, ceil(K/64)]`、`gran_mn = 1`，并且**强制 `MN-major`**。

背后的三条硬件约束非常扎实：
1. 沿 `K` 维每 64 个元素才 2 字节，若按 `K-major` 摆放，连续轴太短，搬运与 L2 sector 效率极差；改成 `MN-major` 才能让大 `MN` 轴连续匹配 `nd2nz`；
2. `L1 → L0` 的 MX SF 指令**没有硬件转置变体**，且 SF 通路带宽在 `heuristics.hpp` 中实测仅 `32 B/cycle`（只有数据通路 `256 B/cycle` 的 1/8），因此 `fp8_gemm.hpp` 还得靠 `kSFKBlocks` 攒批、建独立环形槽并延迟到 `L0 SF copy` 前才 `wait` 来藏延迟；
3. 如果上层传进来的 scale 未通过 `check_sf_layout`（比如还是 FP32、`K-major` 或 `gran_mn > 1`），框架虽然靠**同名 API 兜住了正确性**，代价却是额外启动一次独立 AIV 内核 **`transform_sf`** 读写 `GM` 做打包和转置。

这就带来静态权重和动态激活的剧烈分化：静态权重 $B$ 可以在模型加载时离线转一次、推理期零开销；但动态激活 $A$ 每一步都在变。看一眼作者在 Ascend 950DT / CANN 9.20 冷 L2 下的三组单算子报告（`README` 与 `heuristics.hpp` 口径，非自主实测），就能明白小 `M` 下多一次 `transform_sf` 有多致命：

| FP8 GEMM 形状 `(M, N, K)` | 报告耗时 | 报告算力 / 带宽 | 主导瓶颈与针对性手段 |
| :--- | ---: | :--- | :--- |
| `(4096, 7168, 16384)` 大 M | `1117.6 us` | `861 TFLOPS` (`99.5%`) / `186 GB/s` | 纯 Compute-bound，长 K 多波完全摊薄启动税 |
| `(128, 7168, 16384)` 小 M 大 N/K | `54.8 us` | `549 TFLOPS` / `2456 GB/s` | 跌至算存拐点（~`247 FLOPs/B`）附近，转为权重 HBM 搬运主导 |
| `(128, 576, 7168)` 小 M 小 N | `10.1 us` | `105 TFLOPS` / `564 GB/s` | **算力与带宽双低**：32 个 AIC 大量空核 + 首块冷加载/发射税（GM load issue ~64 cyc、L0/SF issue 40–116 cyc）；源码靠 `kDirectStore`、`kResidentA`（整条 A 常驻 `l1a[0]` 沿 N 复用）救场 |

当整个 GEMM 本体只有 `10–55 us` 时，即使 scale 字节数只有 FP8 矩阵的 `1/32`，额外拉起一个独立 `transform_sf` kernel 的固定启动、调度与落盘同步税也会瞬间成为主角——**动态激活的 `ue8m0x2 + MN-major` 必须由上游动态量化算子融合直出**。

*(顺带辟一个阅读误区：`DeepGEMM-Ascend` README 中提到的稀疏加载与协程流水分别位于 `sparse_mqa_logits` 和 `mega_moe`，并不在 Dense BF16/FP8 GEMM 主路径上。)*

---

## 五、DeepEP-Ascend：同一张外部 Clos 网，怎么拆通信、怎么真重叠

到了 MoE 专家并行通信（`DeepEP-Ascend@3b25377d`），最大的启发是：**不要把通信库当黑盒 `AlltoAll`，要看清控制面、小信号与大载荷分别占用了谁的硬件资源**。

### 1. 同一套 `netlayer 1` 物理网，跑三种分工

`hccl.hpp` 与 `dispatch.hpp / barrier.hpp` 把 MoE 通信精确拆成三层：

| 组件 | 生命周期 | 职责与源码锚点 | 严禁混用的硬边界 |
| :--- | :--- | :--- | :--- |
| **HCCL** | 初始化一次 | 注册 1G HugePage 对称显存、取外部 Clos `layers[1]`、建 `UB_MEM` 对等指针、交换 HCOMM 监听端口（`hccl.hpp` L70–97, L173–194, L283–299） | **热路径不调 `HcclAlltoAll`**；多卡要求偶数 rank，且 `layers[1]` 须全互联 `UB_MEM + UBC_CTP` |
| **UBMEM** | 热路径直访 | AIV 经 `get_sym_ptr` 直接 Load/Store 读写远端 `EPSignals`（rank/expert 计数直方图、barrier 标志）（`dispatch.hpp` L317–324） | **内存语义，仅适合几十 B 小信号**；绝不能拿来搬大块 token 载荷，否则死占 AIV 核、丧失重叠且打不满带宽 |
| **HCOMM + URMA** | 建共享 Jetty + 热路径异步卸载 | 每 AIV 建 1 个共享 `UBC_CTP` Jetty；热路径 AIV 写 SQE/SGE 描述符并 `ring_doorbell()` 后立刻退出，由 URMA 硬件引擎后台异步搬大载荷（`dispatch.hpp` L853–858） | 传输语义，吃满 `netlayer 1` 大包带宽；但后台流量**脱离 NPU stream 追踪** |

### 2. 同流两段式重叠的四条件，与两条生命周期红线

`DeepEP-Ascend` 所有 dispatch/combine 内核都跑在调用者的 `current NPU stream` 上，不靠另开一条通信 stream 抢占 AIV 核，而是把通信拆成 **`Issue`（写 SQE 敲门铃即退）** 与 **`.wait()`（Drain barrier + Copy/Reduce epilogue）** 两段。

![DeepEP-Ascend 同流重叠的真伪与跨算子布局缝隙税](deepep-overlap-and-seams.svg)

*图 2：上：开启 `defer_epilogue = True` 并在 `.wait()` 前插入独立计算，才能让计算核与后台 URMA 硬件引擎真正并行；紧接 `.wait()` 会立刻退化为暴露气泡。下：DeepEP 默认 `row-major` scale 与 DeepGEMM MXFP8 `MN-major` 的接缝税。*

源码里最容易被误读的是 `async_with_compute_stream = True`。**打开这个开关绝不自动等于重叠**：只有同时满足「`defer_epilogue = True` + 在 `dispatch/combine` 与 `.wait()` 之间插入足够长且无数据依赖的独立计算（如 `shared_experts`）+ 避开 HBM/队列争抢」，关键路径才会缩短。如果像 `DeepInfer` 的 `v4_modules/mlp.py` L578–585 那样下一行立刻 `.wait()`，或者设 `defer_epilogue = False`，实际上毫无重叠。

更危险的是后台 URMA **脱离 NPU stream 追踪**带来的两条生命周期红线：
1. **源张量防覆写**：`csrc/buffers/ep.hpp` 的闭包捕获了 `x`、`metadata_send_buffer`、`send_buffer`，这只能防止内存分配器提前把它们回收掉，**防不住调用方在 `.wait()` 之前原地改写 `x`（或修改 `handle.topk_idx`）**；
2. **`EPBuffer` 严禁在途复用**：`dispatch` 与 `combine` 复用同一块 `context->buffer`（按 `max(dispatch, combine)` 分配）与 `EPSignals`，前一次 `.wait()` 完成前绝不可再发起通信或 `destroy()`。

### 3. 一笔必算的显存与字节账：`do_cpu_sync = False` 的 $P$ 倍膨胀

MoE dispatch 接收端需要给展开后的 `recv_x` 分配显存。如果为了消除 CPU-NPU 同步停顿，把 `do_cpu_sync` 设为 `False`（设备侧自己维护计数），接收端在不知道实际路由分布的前提下，只能按**所有 $P$ 张卡的 token 全砸到本卡**的最坏上界预分配（`ep.hpp` L317–319）：

$$N_{\text{expanded, worst}} = \text{align}\!\Bigl(P \cdot T_{\max} \cdot \min(k,\, E_{\text{local}}) + (A - 1)\cdot E_{\text{local}},\; A\Bigr)$$

拿一个具体 Decode 配置口算一遍，立即可见代价量级（`1 MiB = 2^{20}` B）：
- 设 `EP` 卡数 $P = 8$、每卡本地专家 $E_{\text{local}} = 16$、`topk` $k = 4$、`hidden = 4096`、`expert_alignment` $A = 128$、单卡批上限 $T_{\max} = 512$、Dispatch 走 **FP8（`1 B/elem`）**；
- 不含对齐的最坏行数 $= 8 \times 512 \times 4 = 16{,}384$ 行（`64 MiB`）；
- 计入每本地专家最多 $A - 1 = 127$ 行对齐上界：$\text{align}(16{,}384 + 127 \times 16,\; 128) = \text{align}(18{,}416,\; 128) = 18{,}432$ 行；
- 仅 `recv_x` 本体（不含 scale/meta）占用 $18{,}432 \times 4096 \times 1\,\text{B} = \mathbf{72\;\text{MiB}}$（约 `75.50 MB`）；
- 而完全均衡路由时单卡仅收 $512 \times 4 = 2{,}048$ 行（每本地专家恰好 `128` 行对齐，仅 `8 MiB`）——也就是说，`do_cpu_sync = False` 以**约 `8× ~ 9×`（近似 $P$ 倍）的显存与清零流量**，换掉了那一次 CPU-NPU 同步点。

同时还要盯紧两个跨阶段不对等与口径边界：
- **Combine 载荷近翻倍且抢 HBM**：在 `hidden = 7168, topk = 6`、32B UB 对齐下，FP8 Dispatch 单 token 载荷 `7168 + 224 (ue8m0x2) + 96 (meta) = 7488 B`，而 BF16 Combine 达 `14336 + 32 = 14368 B`（约 **1.92×**）；且命中 $\ge 2$ 本地专家时，AIV 本机归约的 HBM 读写还会与 URMA 争抢 HBM 带宽（作者报告 EP128 Combine `272–278 GB/s` 明显低于 Dispatch `313–320 GB/s`）。
- **冻结版实测口径与功能缺口**：作者 README 的 `335–375 GB/s`（EP8–32）测于 **Ascend 950DT + CANN 9.2.0 + 非公开手工调优 PoC HDK**，使用 `16K` 大包冷 L2、计入本地 token 逻辑字节，并通过 `barrier_in_prologue` 拆分计时**排除了 `final epilogue`**。且冻结版本身明确**不支持 `graph capture`、`hybrid communication` 与 `CPU-backed Engram`**，`EPLB` 尚未实现。

---

## 六、收束：N1–N4 跨平台取舍总表与三条评审铁律

把四组算子压成一张“硬件约束 → 优化决策 → 代价 → 绝不采用的反例”的对照表，跨平台评审时可以直接按表查验：

| 算子专题 | 核心硬件约束（950DT 锚点） | 源码采用的优化决策 | 付出的代价 / 隐患 | **明确拒绝**的伪优化反例 |
| :--- | :--- | :--- | :--- | :--- |
| **ZOS 小算子** | `UB` `32 B` 硬对齐；`BIU` 双连续合并；单 `PIPE` 顺序阻塞 | 规则数组 `BR = 8` 走 `4-stage` 流水入 `UB`；随机 `prev` 留 `GM` 标量读 | 尾块须同时守 `[:blk_len]` 写截断与 `if i < blk_len` 掩码防脏读/越界写 | 对非连续 4B 乱序查表硬走 DMA 入 `UB`；把局部 `32 KiB` 缓冲当总 `UB` 容量 |
| **FlashMLA** | `1C2V` 拆核；`MTE2` 队列深 `16`；`L0C` 无原地 rescale 且无 `UB→L0C` 直写（回写 `8192 cyc`） | 锁死 `h_q = 64` + `1C2V`；累加器常驻双 AIV `UB` + `skip-scale`；稀疏 KV 经 `UB` 做 SIMD `ND2NZ (+1 行 pad)` | 引入 `PIPE_V→PIPE_S` 跨核同步；`skip-scale` 阈值受格式上界锁死（FP8 仅 `6`） | 单边 AIV 接收倒出（致 AIC 清 `L0C` 丢另一半部分和）；把阈值放到 `100`（`exp` 上溢 `inf/NaN`） |
| **DeepGEMM** | MXFP8 `L1→L0` SF 无硬件转置且仅 `32 B/cyc`；`FixPipe` 无 bias / 原子加支持 | 默认 `1C2V` 借双 AIV `512 KiB UB` 抗多波写回反压；MXFP8 scale 强制 `ue8m0x2 + MN-major` + `kSFKBlocks` 攒批 | 非对齐动态激活触发独立 `transform_sf` kernel，小 `M` 下固定启动税放大 | 把多波次（`num_blocks > 32`）或带 bias 的 GEMM 强改 `1C0V kDirectStore` |
| **DeepEP** | 外部 Clos 同网双语义（`UBMEM` 占核 vs `URMA` 卸载）；后台 URMA 脱离 stream | 小信号走 `UBMEM`，大载荷走 `HCOMM + URMA`；同流 `Issue + defer_epilogue + .wait()`；可选 `do_cpu_sync = False` | `.wait()` 前禁改源张量、禁复用 `EPBuffer`；无 CPU 同步致 `recv_x` 显存膨胀约 $P$ 倍 | 用 `UBMEM` 搬大块 token 载荷；开 `async` 后紧接 `.wait()` 假装重叠；拿 16K PoC 带宽折算小 batch Decode |

最后，不管未来读到哪一套 NPU 算子库，评判一份局部优化能不能转成端到端收益，反复追问下面这**三条评审铁律**就够了：

1. **警惕 $\alpha$-$\beta$ 反转（大包带宽 ≠ 小包延迟）**：`16K` 大包跑满 `335–375 GB/s` 只能说明带宽项 $\beta$ 健康；到了 Decode 小 batch，主导耗时的是固定延迟项 $\alpha$（kernel 启动、barrier 约 `4 us`、URMA RTT/tail、缺少 Graph Capture 的 host dispatch）以及被单算子微基准切掉的 `final epilogue`。
2. **盯紧上下游物理布局缝隙（单算子最优 ≠ 端到端最优）**：`DeepEP` 默认输出 `row-major` scale（若开 `use_tma_aligned_col_major_sf` 则在 epilogue 后追加 `transpose(0,1).contiguous().transpose(0,1)`），而 `DeepGEMM` MXFP8 强制 `ue8m0x2` `MN-major`——接口名看着严丝合缝，接缝处多出的一趟 HBM 读写与启动税在小 batch 下足以吃掉算子内部省下来的周期。
3. **验证异步重叠的四个前提（异步 API ≠ 关键路径缩短）**：只有「硬件卸载释放计算核 + 延迟回收点（`defer_epilogue`）+ 中间存在足够长且无依赖的独立算子 + 避开 HBM/队列争抢」四条同时成立，端到端关键路径才会真的变短。
