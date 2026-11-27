+++
title = '三档全 FP8 稀疏注意力：从多分辨率数学直觉到 Hopper SM90 工程落地'
date = 2026-11-27
draft = false
summary = '用第一性原理与双账本拆解长视频扩散推理中的 3-Tier（Refine / Skim / Skip）全 FP8 稀疏注意力：讲透 DC+残差量化、虚拟均值与二阶 Jensen 守恒、3D RoPE 正交伴随零重旋、全方差无排序路由，以及每块 18.24 KB 压缩布局与 Hopper QGMMA.E4M3 零转置流水线。'
tags = ['稀疏注意力', 'FP8', 'Hopper SM90', 'CuTe DSL', 'CUDA', 'Diffusion', '视频生成', '推理加速']
showReadingTime = true
showTableOfContents = true
+++

{{< katex >}}

> 在实时分块因果视频扩散渲染器（如 [Zing-1.0](https://arxiv.org/abs/2611.27336) / [Zing-0.5](https://arxiv.org/abs/2609.17909) 对应的 50 层、56 Heads、$D=128$、滑窗 25k–70k tokens 架构）里，注意力层的算力与 KV 显存同时逼近硬件天花板。直觉上大家总想用“Top-K 稀疏 + FP8 量化”一招制敌，但真落到长时推演与 Hopper SM90 内核上，三条捷径都会撞墙：
>
> 1. **硬丢弃（Hard Top-K）**：砍掉 75% 历史块后，Softmax 分母缺失长尾质量，视频背景整体亮度漂移；
> 2. **直接全 FP8 + 滑窗重旋**：块内直流偏置吃光 E4M3 尾数位宽；滑窗反复反量化重旋 RoPE，带宽与误差双失控；
> 3. **纸面稀疏率 ≠ 真实提速**：`torch.topk` 排序、`V` 布局转置、滑窗长度变化触发的 CUDA Graph 重捕获与寄存器溢出，足以把省下的 FLOPs 吃干抹净。
>
> 本文以**信号处理多分辨率逼近**与**字节 / 精度 / 算力双账本**为主线，系统拆解 **3-Tier 全 FP8 稀疏注意力（Refine / Skim / Skip）** 的四条核心数学直觉与 Hopper SM90 工程协同设计。
>
> **口径与边界声明**：本文聚焦方法原理与架构设计（**相关实现源码暂不公开**）。**[仿真]** 为纯 CPU NumPy 可复现合成实验；**[设计核算]** 为按固定张量几何与硬件指令约束推导的字节与资源账本；**[实测]** 为单卡 NVIDIA Hopper SM90（132 SMs，CUDA 13.0）算子级 CUDA Graph 基准，MFU 按有效活跃 FP8 运算量除以 [H100 SXM5 白皮书](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c) 官方稠密峰值 `1979.0 TFLOPS`（不含 2:4 稀疏）核算，MBU 按最小逻辑 HBM IO 除以 `3350.0 GB/s` 核算。**单卡算子实测不等同整模型端到端吞吐或画质验收。**

---

## 一、全局图景：把“硬删减”改写成“多分辨率低通逼近”

传统块稀疏注意力（如 [SpargeAttn](https://arxiv.org/abs/2502.18137)、[SVG](https://arxiv.org/abs/2502.01776)、[Radial Attention](https://arxiv.org/abs/2506.19852) 等）多把历史 KV 池当成“保留或丢弃”的二分类问题。但在视频潜空间中，历史特征是带强烈时空局部性的多频信号——远景天空、静态墙面单 token 权重很低，但成千上万个弱 token 汇聚在一起仍决定着 Softmax 分母质量与全局色彩基调。受 [Triage (TriTile)](https://arxiv.org/abs/2610.35706) 的三档近似思想以及 [PISA](https://arxiv.org/abs/2602.01077) / [SLA](https://arxiv.org/abs/2509.24006) 保留长尾质量思路的启发，我们在 Hopper FP8 流式渲染场景中将其收敛为一套全 FP8 统一内核。

**3-Tier 的核心原则很朴素：永不丢弃任何历史块，而是按信息复杂度把候选历史池 $[0, M_{\text{cand}})$ 完备、互斥地分配到三种分辨率上，并在同一个 [Online Softmax](https://arxiv.org/abs/1805.02867) 主循环内统一归约。**

![3-Tier 全 FP8 稀疏注意力架构与多分辨率逼近数据流](three-tier-architecture.svg)

*图 1：从 2D 空间近方阵切块出发，经 Single-Router 与边际价格 $\pi$ 无排序二分，将历史候选池完备互斥地分为 Refine（64 点/块）、Skim（4 点/块）与 Skip（1 点/块），在同一 Online Softmax 主循环内顺序归约。*

以 `64` tokens/块（4 个 `16`-token 象限子块）为例，稳态滑窗下三档分工如下：

- **Phase 1 · Refine（64 点/块，~25% + 豁免近邻）**：高纹理、剧烈运动或强相关块，逐 token 精确重构；
- **Phase 2 · Skim（4 点/块，16× 压缩，~23%）**：4 个象限间差异大、象限内平滑的中尺度结构块，用 4 个象限均值代理；
- **Phase 3 · Skip（1 点/块，64× 压缩，~51%）**：平坦或弱关联块，压缩为 1 个带基数与方差修正的虚拟均值 Tile 保底。

下面四条定理逐一交代每一档背后的数学直觉。

---

## 二、数学第一性原理：四条定理各自解决什么物理灾难？

### 定理 1（Refine）：为什么必须拆成“高精度 DC + FP8 残差”？

视频潜空间在 2D 局部块内高度平滑，且 Transformer 激活普遍存在通道级直流偏置（DC Outlier，也是 [SageAttention](https://arxiv.org/abs/2410.02367) / [SageAttention2](https://arxiv.org/abs/2411.10958) 强调平滑 $K/V$ 均值的核心动因）。若对 64-token 块的原始 $K_b, V_b$ 直接按块最大值量化到 [FP8 E4M3](https://arxiv.org/abs/2209.05433)（仅 3 bit 尾数，满量程 $\pm 448$），大部分动态范围会被各 token 共享的常数偏置吞掉，真正决定注意力排序的块内微差反被量化成粗台阶。

把每块拆为**块均值直流项（DC）**与**去均值交流残差（AC Residual）**：

$$K_b = \mathbf{1}\bar{k}_b^\top + \Delta K_b, \qquad V_b = \mathbf{1}\bar{v}_b^\top + \Delta V_b$$

代回注意力的两次矩阵乘，用分配律把公共块均值从 64 列里提出来，计算自然拆成“极轻的高精度直流项 + 主体纯 FP8 残差矩阵乘”：

$$q K_b^\top = \underbrace{(q \bar{k}_b^\top)\mathbf{1}^\top}_{\text{1 次向量点积，广播至 64 列}} + \underbrace{q \Delta K_b^\top}_{\text{纯 FP8 Tensor Core}}, \qquad P_b V_b = \underbrace{\Bigl(\sum_{j=1}^{N_b} p_{b,j}\Bigr)\bar{v}_b}_{\text{行和标量乘，1 次 FMA}} + \underbrace{P_b \Delta V_b}_{\text{纯 FP8 Tensor Core}}$$

- **数学直觉**：`BF16` 均值 $(\bar{k}_b, \bar{v}_b)$ 吸收块级偏置与通道离群值；零均值残差 $\Delta K_b, \Delta V_b$ 动态范围大幅收敛，E4M3 的 3 bit 尾数全数用于刻画有效高频变化。
- **工程收益**：每 64-token 块仅多出 1 次向量点积与 1 次标量 FMA，算力占比 `< 2%`，却将高偏置通道（$\text{DC}/\sigma=8$）下的 FP8 输出相对误差从 `0.70%` 压低 **10×** 至 `0.07%`（图 2B，10 次独立种子均值）。

### 定理 2（Skim & Skip）：虚拟均值 Tile 与二阶 Jensen 守恒

如果一个 64-token 块没进 Refine，我们打算用它的均值向量 $(\bar{k}_b, \bar{v}_b)$ 当代表送进 Softmax，千万别直接把它当成 1 个普通 token 来算——那样会同时算少两笔账：

1. **人数账（基数补偿 $+\ln N_b$）**：这个均值点背后站着 $N_b$ 个真实有效 token（满块 64 个，尾块如 52/60/61 个）。如果直接让它和 Refine 里的单个 token 平起平坐，相当于把一整块人的投票权重凭空缩水了 $N_b$ 倍！为了让“1 个代表顶 $N_b$ 票”，必须把它的指数权重乘上 $N_b$；放到 Softmax 之前的 logit（对数域）里，因为 $e^{x + \ln N_b} = N_b e^x$，就是给 logit 加上 **$\ln N_b$**。
2. **偏心账（二阶 Jensen 修正）**：指数函数 $\exp(\cdot)$ 天生“偏爱高分”。举个极简单的例子：假设块里一半 token 得分 `0`、一半得分 `4`，平均分是 `2`——先取平均再算指数只有 $e^2 \approx 7.4$，但真实的指数平均是 $\frac{1}{2}(e^0 + e^4) \approx 27.8$，**差了近 4 倍**！只要块内各 token 不完全一样（方差大于 0），只拿均值算出的权重就必然偏小，而且块内越离散、Query 模长 $\|q\|_2$ 越大，算少得越多。

把这两笔账补齐，利用块内 Key 的归一化离散度 $\tau_{K,h,b} = \frac{\operatorname{tr}(\Sigma_{K,b,h})}{2D}$（本质上衡量块内 Key 偏离均值的平均离散程度），就得到 `Skip` 虚拟均值 Tile 的统一近似公式：

$$\sum_{j=1}^{N_b} \exp\!\bigl(s\, q^\top k_{b,j}\bigr) \approx N_b \exp\!\Bigl(s\, q^\top \bar{k}_b + \min\!\bigl(s^2 \|q\|_2^2 \,\tau_{K,h,b},\; 4.0\bigr)\Bigr)$$

- **通俗直觉**：公式里三项各司其职——$s\,q^\top\bar{k}_b$ 管平均相似度，$+\ln N_b$ 把缩水的票数补回来，$+\min(s^2\|q\|_2^2\tau_{K,h,b}, 4.0)$ 把指数偏爱高分那部分红利找回来（上限 `4.0` 防止个别极端 Query 补过头）。如果一个块内部本身分成几片不同区域（比如半边前景、半边天空），用 1 个代表还是太粗，就交给 **`Skim`** 分成 4 个 16-token 象限代表，每个非空象限各自补上 $+\ln N_{b,s}$（空象限置 $-\infty$），既省 16× 计算又能保留中尺度轮廓。
- **仿真对比**：在带 2D 象限结构的 `[仿真]` 中（图 2A），25% Refine 保留率下 Hard Top-K 相对 L2 误差高达 **`109.13%`**；补上人数账（Virtual Mean）立降至 `11.87%`；再补偏心账（二阶 Jensen）降至 `9.13%`；引入 4 象限 Skim 组成完整 3-Tier 后压至 **`3.70%`**。

### 定理 3（滑窗零重旋）：3D RoPE 的 $SO(2)$ 正交伴随不变性

流式视频每前进一个 chunk，历史 KV 产生时间平移 $\Delta t$。若每次把常驻 FP8 历史反量化、乘时间旋转矩阵 $R_t(\Delta t)$ 再重编码回 FP8，不仅吃光带宽，量化噪声还会逐帧滚雪球（图 2C 红线，24 步累计最大 logit 误差滚至 **`2.81`**）。

3D [RoPE](https://arxiv.org/abs/2104.09864) 的 32 维时间子空间构成 $SO(2)$ 正交群，满足伴随恒等式 $R_t(\Delta t)^\top = R_t(-\Delta t)$：

$$\bigl\langle q,\; R_t(\Delta t)\, k^{(0)} \bigr\rangle = \bigl\langle R_t(-\Delta t)\, q,\; k^{(0)} \bigr\rangle, \qquad \bigl\|R_t(-\Delta t)\, q\bigr\|_2^2 = \|q\|_2^2$$

- **数学直觉**：历史常驻 FP8 残差、Skim 与 Skip 摘要**永久冻结在初始相位** $k^{(0)}$，只把体量小得多的当前 Query 逆旋 $-\Delta t$ 得到 $q_{\text{win}} = R_t(-\Delta t)q$！
- **附赠红利**：正交旋转严格保范数，$\|q_{\text{win}}\|_2^2 = \|q\|_2^2$，因此定理 2 的 Jensen 修正项**天然旋转不变**。`[仿真]` 中（图 2C 蓝线），逆旋 `q_win` 与重旋 KV 的最大 logit 差仅为 **`6.22e-15`**，范数差 `2.84e-14`。
- **工程细节**：体量极小的 BF16 DC 均值 `k_blk_mean` 在入核前预先对齐，故 Phase 1 DC 项用原 `q`，而 Phase 1 残差、Phase 2 Skim、Phase 3 Skip 统一按 `block_is_shifted[b]` 标志在 `q` 与 `q_win` 间切换。

### 定理 4（路由器）：全方差分解与单一价格 $\pi$ 无排序二分

有了三档计算，接下来的问题是谁进 `Refine`、谁进 `Skim`、谁留给 `Skip`？定理 4 用三层很直观的思路把这件事拆得明明白白：

1. **先看“块内有多乱”，别只看平均分（复杂度增益 $C_b(q)$）**：
   一块纯白墙面哪怕和当前 Query 的平均内积不低，但里面 64 个 token 几乎长得一模一样——给它 64 倍算力做 Refine 纯属浪费，Skip 用 1 个均值点就能近乎零误差代理；相反，藏着人物五官或剧烈运动边缘的块内部差异极大，哪怕平均分略低，丢给均值代理也会瞬间糊掉。因此路由器把 Key 自身离散度 $J_b(q)$ 与 Key-Value 联动残差 $R_b(q)$ 合成复杂度因子 $C_b(q) = J_b(q) + R_b(q) + 0.05$，高纹理块自动抬权、纯色平坦块自动降权。

2. **再看“乱在象限之间，还是乱在象限里面”（全方差分解）**：
   把一个 64-token 块按 2D 空间切成 4 个 16-token 象限，统计学里的**全方差定律**告诉我们，块的总离散度恰好拆成两半——**四个象限之间的差异 $\tau_{\text{between}}$**，加上**每个象限内部自己的差异 $\tau_{\text{within}}$**：

$$\tau_{\text{total}} = \tau_{\text{between}} + \tau_{\text{within}}, \qquad \alpha_k = \operatorname{clip}\!\left(\frac{\tau_{\text{within}} + 0.95\times 10^{-5}}{\tau_{\text{total}} + 10^{-5}},\; 0.05,\; 0.95\right)$$

   - **想象一块横跨“蓝天与白墙交界线”的区域**：上半边全是蓝、下半边全是白——象限之间差别极大（$\tau_{\text{between}}$ 占大头），每个象限内部却很干净（$\tau_{\text{within}} \approx 0$），此时 $\alpha_k$ 很小、$1-\alpha_k$ 接近 `1`。对这种块，从 1 个点（Skip）升级到 4 个象限均值（Skim），只需极少算力就能把绝大部分误差一扫而空，**性价比最高**！
   - **反过来，想象一块密密麻麻的草地噪点**：四个象限内部各自乱成一团（$\tau_{\text{within}}$ 占大头，$\alpha_k$ 很大），升成 4 个象限均值也抓不住细节，交给 Skim 既费算力又不解渴，不如按重要性直接进 Refine 或安心待在 Skip。
   - 把块的概率重要性 $p_b$ 乘上 Skim 能消除的方差比例 $(1-\alpha_k)$，就得到把该块升级到 Skim 的**边际收益** $u_{\text{sk}} = (1-\alpha_k)\,p_b$。

3. **最后用“统一及格线 $\pi$”干掉昂贵的全局排序**：
   传统 Top-K 像“每次考试都把全校几百个块从高到低精确排一次名次再录取前 $K$ 名”——排序在 GPU 上很慢（约占路由器 `30%` 耗时），还会打乱原本连续的块号。沿用 [Triage](https://arxiv.org/abs/2610.35706) 的单一计算价格思想，定理 4 划定一条统一的边际收益“及格线” $\pi$（可由配额锚定，也可显式给定）：进 Refine 配额者入 `Refine`，余下满足 $u_{\text{sk}} \ge \pi$ 者入 `Skim`，其余自动归 `Skip`。

**工程妙笔**：有了及格线 $\pi$，内核再也不用调 `torch.topk` 做全局排序！直接在线程寄存器里算 Softmax 概率并做 **8 步二分查找**锁出阈值、再经前缀和一次紧凑写出——不仅省掉约 `30%` 路由耗时，输出块号还天然保持**单调递增顺序**，顺手把后续注意力的随机散读拉回对 HBM/L2 极其友好的顺序访存。

![反事实数学仿真：三项核心定理的误差与数值等价性验证](counterfactual-math-sim.png)

*图 2（`[仿真]`，纯 CPU NumPy）：A. 对数坐标下 25% Refine 保留率误差从 Hard Top-K 的 109.13% 逐级降至 3-Tier 的 3.70%；B. 10 次随机种子均值下，强偏置通道 DC+FP8 残差较直接 FP8 降误差 10×；C. 反复重旋 FP8 KV 误差飙至 2.81，定理 3 逆旋 `q_win` 锁定 $10^{-15}$ 机器精度。*

---

## 三、工程落地与 Hopper SM90 硬件协同

数学优势能否变成真实微秒收益，取决于显存账本、布局方向、指令级流水线和系统零税闭环。

![每块 18.24 KB 显存账本与 Hopper SM90 零转置流水线](sm90-memory-layout-pipeline.svg)

*图 3（`[设计核算]`）：上：单 Block（64 Tokens）× 单 Head（D=128）常驻显存逐字节核对；下：`K` 行主序与 `V_colmajor` 直喂 Hopper `QGMMA.E4M3`、1WG/2WG 自动分派及零重捕获 CUDA Graph。*

### 1. 精确到字节的常驻压缩 KV 账本（`18,244 B / blk`）

| 字段（单块 64 Tokens × 单 Head, $D=128$） | 形状与 Dtype | 服务阶段 | 精确字节 |
| :--- | :--- | :--- | ---: |
| `k_res_fp8` | `[64, 128]`, `float8_e4m3fn`（行主序） | Phase 1 Refine $QK^\top$ | `8,192 B` |
| `v_res_fp8` | `[128, 64]`, `float8_e4m3fn`（`V_colmajor`） | Phase 1 Refine $PV$ | `8,192 B` |
| `k_sub_mean_fp8` + `v_sub_mean_fp8` | `[4, 128]` + `[128, 4]`, `float8_e4m3fn` | Phase 2 Skim | `1,024 B` |
| `k_blk_mean` + `v_blk_mean` | `2 × [128]`, `bfloat16` | Phase 1 Refine DC | `512 B` |
| `k_blk_mean_fp8` + `v_blk_mean_fp8` | `[1, 128]` + `[128, 1]`, `float8_e4m3fn` | Phase 3 Skip | `256 B` |
| Scales 与二阶统计量 | `9` 块级 + `8` 子块级 `float32` | 路由 + 反量化 + Jensen | `68 B` |
| **合计（3-Tier 压缩 KV）** | **三档自包含** | **全链路** | **`18,244 B`（`18.24 KB` / `17.82 KiB`）** |

- 相对**标准单份 BF16 KV**（`32,768 B = 32.77 KB`）：省 **`-44.3%`**；
- 相对**旧多粒度 BF16 备份**（`48.0 KB`）：省 **`-62.0%`**；
- 摘要与统计量合计仅 **`1,860 B`（~10%）**，却撑起了整套 Skim、Skip 与二阶路由。

### 2. `V_colmajor` 零转置直喂 Hopper `QGMMA.E4M3`

与 [FlashAttention-3](https://arxiv.org/abs/2407.08608) 面临的硬件约束一致，Hopper `QGMMA.E4M3`（[PTX ISA `wgmma.mma_async`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)）要求归约维内存连续（K-major）。$QK^\top$ 沿 $D=128$ 归约，`k_res_fp8` 存 `[M, H, 64, 128]` 原生满足；而 $PV$ 沿序列维 $N=64$ 归约，若 `V` 仍行主序存储，每次算注意力都要在 SMEM 里做昂贵的 FP8 在线转置。

历史 KV 一生只写一次、却要被后续数十步反复读取——因此 3-Tier 在写入池时直接将 `v_res_fp8`、`v_sub_mean_fp8`、`v_blk_mean_fp8` 按 **`V_colmajor`**（$N$ 维连续）落盘，借助 [CUTLASS / CuTe DSL](https://docs.nvidia.com/cutlass/latest/) 经 TMA 128B Swizzle 零转置直喂 `QGMMA.E4M3`。底层 SASS 审计（`[设计核算]`）证实：**所有核心路径均由纯 `QGMMA.E4M3` 驱动，`0` 条 `HGMMA` 回退，`REG:128, STACK:0, LOCAL:0, STL=0, LDL=0`**；常规三档稀疏走 **1WG** 压低控制流开销，`100% Refine` 保护模式自动切 **2WG 乒乓**吃满算力。

### 3. 2D 近方阵分块、CosGate v2 与零税系统闭环

1. **2D 近方阵 + `block_valid_len` 掩码**：480p 潜空间每帧 `390` tokens（$13\times 30$），按 2D 象限主序切为 7 块，有效长度固定为 `{52,52,52,52,61,61,60}`；打包时清零 padding 残差、三阶段按 `block_valid_len` 精准屏蔽，杜绝尾部污染。
2. **Single-Router-per-Chunk 与 CosGate v2**：每个 chunk 仅首步路由一次，批量生成后续全部去噪步及滑窗偏移掩码（**后续步 `0.00 ms` 路由开销**）。5 段语义标签（`TEXT / REF_VIS / SINK / WIN_SRC / WIN_FIN`）在借鉴 [StreamingLLM](https://arxiv.org/abs/2309.17453) 保留首帧 Sink 与保护参考图人物一致性的同时，当长视频转弯导致首帧 Sink 块余弦 Z-score 跌破阈值时施加 $C^0$ 平滑虚拟驱逐，根治过时背景穿模。
3. **零重捕获 CUDA Graph + Wavefront 原地压缩**：滑窗动态长度封装进 32-int 设备张量 `sparse_meta`，内核间接寻址，稳态 **0 次 `cudaMalloc`、跨滑窗零重捕获、Graph 重放误差 `0.0`**；驱逐老块后通过波前宽度 $\le \min\_\text{shift}$ 的 Disjoint Wavefront 核原地前移存活块，严格保证同波内 `dst < src` 无读写冲突，零额外拷贝显存。

---

## 四、诚实的性能账本与适用边界

下表汇总单卡 Hopper SM90（132 SMs，CUDA 13.0，`H=56, D=128`，480p 尾块）五负载 CUDA Graph `[实测]` 数据（`warmup=25, active=100`）：

| 负载（`H=56, D=128`） | Ref/Skm/Skp | Dense / Triton (µs) | CuTe SM90 | 提速 (Dense / Tri) | MFU · 等价 · CosRef |
| :--- | :---: | :---: | ---: | :---: | :---: |
| `S1` 短窗+Shift (`896×168`) | 26/24/50% | 392.6 / 513.6 | **342.1 µs** | **1.15×** / 1.50× | 12.2% · 703T · 0.99994 |
| `S2` 稳态全窗 (`896×458`) | 26/23/51% | 1120.5 / 1006.9 | **688.7 µs** | **1.63×** / 1.46× | 14.7% · **951T** · 0.99992 |
| `S3` 4-Latent (`1792×458`) | 26/23/51% | 2209.9 / 1987.8 | **1404.8 µs** | **1.57×** / 1.42× | 15.4% · 933T · 0.99992 |
| `S4a` 短窗 100%Ref (`896×168`) | 100/0/0% | **424.7** / 1085.8 | 613.1 µs | 0.69× / 1.77× | 19.8% · 392T · 0.99995 |
| `S4b` 全窗 100%Ref (`896×458`) | 100/0/0% | **1130.5** / 2852.4 | 1515.6 µs | 0.75× / 1.88× | 21.9% · 432T · 0.99993 |

> 在收敛为单一默认路径并全三档接入 `q_win` 后的复测中，CuTe 相对 Triton 五负载提速进一步稳在 **`1.52× / 1.51× / 1.59× / 1.81× / 1.85×`**；同卡 Paired A/B（`H=28, Mq=74, Mk=450`）显示：预计算 `q_win` 相对同组基线增量 **`+3.11%`**，核内实时 `cos/sin` 旋转为 **`+7.88%`**，长窗下预计算 `q_win` 性价比更高。

![SM90 五负载实测账本与时间平移方案 A/B 对比](sm90-benchmark-ledger.png)

*图 4（`[实测]`）：左：SM90 五负载 CUDA Graph 单层耗时，稳态全窗 `S2` 达 `1.63×` Dense 加速，`S4a/S4b` 诚实呈现 100% Refine 保护模式的显存-算力权衡；右：同卡 Paired A/B 对比开启定理 3 时间平移的两种工程路径，预计算 `q_win` 增量远低于核内实时 `cos/sin` 旋转。*

### 三条诚实边界

1. **`100% Refine` 换的是显存统一，而非单层更快**：`S4a/S4b`（第 0 层与预热 chunk 保护）因叠加 DC 修正与反量化，慢于高度优化的 BF16 Dense（`0.69×–0.75×`）；其价值在于**全网只维护唯一一份 `18.24 KB/blk` 压缩池**，避免双份 KV 显存翻倍，而占绝对主体的稳态层（`S2/S3`）交出 **`1.57×–1.63×`** 真实提速与 **`0.99992+`** 余弦相似度。
2. **有效 FP8 MFU 仅 12%–22% 的真相**：分子严格剔除了 Skim/Skip 凑 64 列 WGMMA Tile 的零填充，且最小逻辑 MBU 仅 `4.7%–9.1%`——说明当前稀疏内核受限于 Warp 内索引与控制流气泡而非 HBM 带宽，这也是后续挖潜的主战场。
3. **验证范围**：上述为单卡算子实测（不含路由准备、FFN/VAE 与跨卡通信）；整模型吞吐受 Amdahl 定律约束，端到端 FPS 与主观画质需在完整扩散链路独立验收。

---

## 小结

回看 3-Tier 全 FP8 稀疏注意力，每一条数学性质都精准咬合着一块硬件约束：去均值拆 DC 解锁 `FP8 E4M3` 与 `V_colmajor` `QGMMA`；2D 象限与全方差分解压住低/中频误差并旁路排序；$SO(2)$ 正交伴随 `q_win` 保住历史池零重旋与 Jensen 范数不变性，撑起零重捕获 CUDA Graph 与原地 Wavefront 压缩。**好的稀疏注意力，从来不是把矩阵挖成蜂窝，而是让数学误差、字节布局与硬件指令在同一本账上共振。**

---

## 参考文献与技术报告

### 技术报告与硬件规范
- [Zing-1.0: A Playable World System Built on Controllable Rendering](https://arxiv.org/abs/2611.27336) — Zing Team, 2026（可交互世界系统与分块因果流式视频渲染器技术报告）
- [Zing-0.5: Toward Playable Worlds with Real-Time Joint Action and Text Control](https://arxiv.org/abs/2609.17909) — Zing Team, 2026（实时联合动作与文本控制的自回归世界模型技术报告）
- [NVIDIA H100 Tensor Core GPU Architecture Whitepaper](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c) — NVIDIA, 2022（Hopper SM90 架构、TMA、WGMMA 与 H100 SXM5 算力/带宽规范）
- [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) & [CUTLASS / CuTe DSL Docs](https://docs.nvidia.com/cutlass/latest/) — NVIDIA（`wgmma.mma_async`、异步代理与 CuTe 布局代数官方文档）
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) — Micikevicius et al., 2022（FP8 E4M3 / E5M2 标准数值格式）

### 三档多分辨率稀疏与量化注意力
- [Triage (TriTile): Skip, Skim, or Refine Attention Tiles in Video Diffusion Transformers](https://arxiv.org/abs/2610.35706) — Kim et al., 2026（三档自适应近似与单一计算价格 $\pi$ 路由框架）
- [PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers](https://arxiv.org/abs/2602.01077) — Li et al., 2026（在 Online Softmax 内以块级近似替代硬截断以守恒长尾质量）
- [SageAttention](https://arxiv.org/abs/2410.02367) / [SageAttention2](https://arxiv.org/abs/2411.10958) / [SpargeAttention](https://arxiv.org/abs/2502.18137) — Zhang et al., ICLR / ICML 2025（通道离群值平滑、低比特量化与免训练块稀疏注意力）
- [Sparse VideoGen (SVG)](https://arxiv.org/abs/2502.01776) & [SVG2](https://arxiv.org/abs/2505.18875) — 2025（时空头分类与语义聚类视频稀疏注意力）
- [Radial Attention](https://arxiv.org/abs/2506.19852) / [SLA](https://arxiv.org/abs/2509.24006) — 2025（时空能量衰减稀疏与稀疏—线性混合注意力）

### 注意力内核、位置编码与流式滑窗基础
- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) — Milakov & Gimelshein, 2018（Online Softmax 流式归约）
- [FlashAttention](https://arxiv.org/abs/2205.14135) / [FlashAttention-2](https://arxiv.org/abs/2307.08691) / [FlashAttention-3](https://arxiv.org/abs/2407.08608) — Dao, Shah et al., NeurIPS 2022–2024（IO-aware 分块、Warp-Specialization 与 Hopper TMA/FP8 注意力）
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) — Su et al., 2021（正交旋转位置编码 RoPE）
- [Efficient Streaming Language Models with Attention Sinks (StreamingLLM)](https://arxiv.org/abs/2309.17453) — Xiao et al., ICLR 2024（流式滑窗 Attention Sink 机制）
