+++
title = '视频扩散组合加速的真实账本：当 Speculative Forcing、QuantSparse 与 FlashTopK 放进同一条推理路径'
date = 2026-11-23
draft = false
summary = '把 Speculative Forcing、QuantSparse 与 FlashTopK 放到固定双卡 CausVid Wan 路径下统一对账：拆穿 40%×15%=6% 加速比幻觉、冻结 KV 与生命周期缺口、CPU Offload 25.1 ms 搬运墙，以及 FlashTopK 精确恢复与 CUDA Graph 接入暗坑。'
tags = ['Diffusion', '视频生成', 'Speculative Forcing', 'QuantSparse', 'FlashTopK', 'vLLM-Omni', '推理加速']
showReadingTime = true
showTableOfContents = true
+++

{{< katex >}}

> 本文延续 [《Z-Cache 的系统账本》](/notes/diffusion/zcache-system-view/) 的视角，不再孤立评价单个近似算法的纸面增益，而是把三条热门视频扩散加速路线——[Speculative Forcing](https://arxiv.org/abs/2610.22347)（逐 token 早退）、[QuantSparse](https://arxiv.org/abs/2509.23681)（低比特量化 + 稀疏注意力 + 残差补偿，本文为定向联读，聚焦耦合误差、MSAD 与 SSAR 系统成本）与 [`FlashTopK`](https://github.com/Tencent-Hunyuan/FlashTopK/tree/090902abad86e5bb3324519124a680122fff91a1)（精确 Top-K 索引筛选器，冻结提交 `090902ab`）——拉进同一条真实推理路径（`vLLM-Omni` 的 `causvid_wan_self_forcing.yaml`，冻结提交 `fc308a7f`）下做统一对账。
>
> **数据口径**：**[论文]** 为原文在指定硬件与步数下的报告数字；**[源码]** 为冻结仓库调用链与契约核验；**[估算]** 为固定负载假设下的容量、周期与带宽下界口算。本文**不含真实 GPU 模型权重实测、多卡性能验收或视觉画质验收**；结论仅用于指导方案评审与上线门禁，不批准朴素组合直接上线。

在视频扩散推理的方案评审会上，最常看到这样一份诱人的组合提案：

> “在双卡 CausVid Wan 路径（每段 `3` 个 noisy step + `1` 个 clean step）上，叠三层加速：token 早退把活跃 Query 压到 `40%`，稀疏注意力再把密度压到 `15%`，再抄一份 50 步论文里的残差补偿（`interval = 5`）并把补偿张量全卸载到 CPU、GPU 只留 `0.1 GiB` 双缓冲。这样剩余计算只剩 `40% × 15% = 6%`（约 `16×` 提速），KV 也只存 40%，双缓冲还能藏住搬运！”

如果把这份 RFC 放进真实系统和物理带宽账本里逐条核对，几乎每一句都会亮红灯：

1. **纸面倍数绝不能直接相乘**：`40% × 15% = 6%` 漏掉了全量 clean step、非注意力层、通信、VAE 解码与新增校验/重排开销，且 3 步链根本凑不够 50 步论文的 `interval = 5` 摊销周期。
2. **省掉活跃 Query，不等于删掉冻结 KV**：当前 chunk 里已经早退的 `60%` token 只是不再更新自己的 latent，剩余 `40%` 活跃 Query 做自注意力时**仍必须读取完整 $N$ 行 KV**；若新版本槽只写 40% 行，Attention 会直接读到内存池复用残留的脏字节。
3. **双缓冲不消除总流量**：单 rank 15 层的全 shape BF16 补偿约占 `0.402 GiB`（`411.3 MiB`）；按 `16 GiB/s` 有效 PCIe H2D 带宽，每步搬运光速下限高达 **`25.1 ms`**，一旦单步 GPU 计算是 `20 ms`，双缓冲根本藏不住。

下面顺着四份机制账本逐一拆解，最后给出一份可直接套用的三道上线门禁清单。

---

## 一、Speculative Forcing：冻结的是草稿，不是上下文 KV

[Speculative Forcing](https://arxiv.org/abs/2610.22347) 的直觉很清晰：同一段视频 chunk 里，静态背景 token 往往一两步就稳了，没必要陪着剧烈运动的前景 token 跑满全部去噪步。但落到系统实现时，必须先厘清三条极易混淆的语义边界：

1. **冻结输出 ≠ 删掉 KV**：当 token $A$ 在第 $k$ 步被判定接受后，系统锁定它的 clean 草稿、停止它后续的去噪前向，但**保留它在接受那一刻产出的逐层 KV 供剩余活跃 token $B$ 继续读取**。因此活跃 Query 长度缩减为比例 $a = A/N$ 时，最多只让对应自注意力矩阵乘的 FLOPs 接近原来的 $a$，而当前 chunk 的可读 KV 上下文长度仍是完整的 $N$。
2. **Clean pass 是历史刷新，不是误判回滚**：整个 chunk 的所有 noisy step 结束后，系统把拼装好的最终 chunk 送入一次全量 `clean pass`（$t=0$，不再更新 latent），目的是为**下一个 chunk** 刷新干净的历史 KV，**绝不会回滚或修订本 chunk 已经接受的 token**。本 chunk 内的接受是不可逆的。
3. **在线判据是经验代理，不是无损证书**：原文离线监督目标定义为归一化差距

$$r_k(i) = \frac{\|X_k[i] - X_{4,\text{full}}[i]\|_2}{\operatorname{median}_j \|X_{4,\text{full}}[j]\|_2}$$

这里参考对象 $X_{4,\text{full}}$ 是**同初噪条件下所有 token 完整跑满 4 步的输出**（而非真实视频），分母是整个 chunk 参考范数的中位数。在线想算真实 $r_k(i)$（oracle），必须先把原本想省掉的 4 步全算完——这就是为什么原文表格里 oracle 的 FPS 标着 `N/A`，它只能做离线诊断，不是免费验证器。无论是免训练的 L2 距离代理（首步比 clean bank 最近邻、后续比同一活跃 token 相邻草稿变化量），还是冻结主干训练的末层时空卷积 `learned head`，都属于经验信号：相邻两步变化很小（例如标量轨迹 `1.00 → 1.01 → 1.40 → 1.80`）绝不保证离最终 4 步结果足够近。

看三组 `[论文]` 实测口径，更能打破“平均步数少就一定更快、指标持平就等于无损”的幻觉：

| 实验与配置 `[论文]` | 报告数字 | 必须看清的证据边界 |
| :--- | :--- | :--- |
| LongLive 5 秒短视频（单 H100） | 平均步数 `4 → 1.68`；DiT-only FPS `26.40 → 41.74`（`1.58×`）；VBench `83.08 → 83.21` | 计入必跑的 `1` 步 clean 后，token-linear 理想加速上限仅为 $(4+1)/(1.68+1) = 1.87\times$ 而非 $4/1.68 = 2.38\times$；且 `41.74 FPS` **排除了 VAE encode/decode**，不等同完整服务速度 |
| Lingbot 粒度消融 | `chunk-wise`：`2.61` 步 / `25.2 FPS` / 质量 `82.54` / Drift `3.214`<br>`token-wise`：`2.55` 步 / `24.5 FPS` / 质量 `82.65` / Drift `2.839` | **`token-wise` 平均步数更少，吞吐反而更低**：非空尾轮固定启动税、全网格 verifier、索引重排与冻结 KV 读取都会吃掉理论省算 |
| Lingbot 阈值放宽（$\epsilon: 0.24 \to 0.32$） | FPS `24.5 → 28.3`，但质量 `82.65 → 82.07`、Drift `2.839 → 3.398` | 提高接受阈值从来不是免费提速；早退冻结会改变后续上下文，不能用单步分数单调性推出整段视频无损 |

---

## 二、单路径迁移实勘：把早退塞进 CausVid Wan，卡在哪些状态契约？

为了避免纸上谈兵，我们把比较对象锁死在 `vLLM-Omni` 的固定单路径：`causvid_wan_self_forcing.yaml` → `CausVidWanPipeline` → `WanCell`（冻结提交 `fc308a7f`，`[源码]`）：
- **固定拓扑**：`7` chunks，每 chunk 串行执行 `3` 个 noisy steps + `1` 个全量 clean step（`s = 3, t = 0`）；`step_replicas = 1`、`pipeline_parallel_size = 2`（30 层均分两卡，每 rank 15 层）、历史窗口 `H = 6`、默认非流式 decode（全部 chunk 完成后 `all_gather_object` 拼时间轴再由 rank0 做 `vae.decode`）。
- **默认 1.3B 几何**：`batch = 1`、`D = 1536`、`12 heads × 128`、单 chunk patch token 数 $N = 3 \times 30 \times 52 = 9360$；按 `noisy.py` 的容量公式，每层在底层常驻内存池里预分配 **`10` 个整 chunk KV 版本槽**。

很多工程师读完这套代码会觉得“离 Speculative Forcing 只差临门一脚”——毕竟源码里已经有了版本化 KV 池、`kv.publish`、`retain` 和 `finished`。但只要顺着生产—消费—回收链往下追，就能看到如果只在 `paged_write_attn` 前把 `Q/K/V` 按 `active_idx` gather 成 `A` 行、不写非 active 行，会立刻触发**三层连环崩塌**：

![Speculative Forcing × CausVid 混合态去噪步的冻结 KV 网格与生命周期](mixed-age-kv-lifecycle.svg)

*图 1：左/中：混合态去噪步中，40% active Q 仍须读取含 60% 冻结 KV 的完整 N 行 KV 池。右：CausVid 每步为当前 chunk 分配新版本槽，若仅写 40% active 行，未写槽位暴露的是内存池复用残留的脏字节。下：单 chunk 从 3 个 noisy step 到全量 clean pass 刷新历史 KV 的生命周期。*

1. **写入长度与广播陷阱**：源码中 `video_slots` 是当前 chunk 全部 $N$ 行的连续写地址，而传进来的 `k_curr / v_curr` 只有 $A$ 行——通常 `1 < A < N` 直接形状不匹配报错；更隐蔽的是当 `A = 1` 时，PyTorch 索引赋值可能静默广播，把同一个 token 的 KV 覆写进整整 $N$ 行，连异常都不抛！
2. **新槽未写行 ≠ 上一步冻结 KV**：`noisy.py` 为每个 `(req, chunk, step, layer)` 分配的是一个**全新版本槽**，旧槽超过 `last-use` 后被放回 `free` 列表但**并不清零**；而 `noisy_pp_plan.py` 选的历史版本只覆盖 `prev < chunk`，根本不含当前 chunk 上一步的冻结 token。哪怕把写地址改成 `video_slots[active_idx]`，未写的 $N-A$ 行里装的也是其他版本残留的脏字节。要让冻结 KV 合法可读，必须显式建立继承/映射协议，并把新的消费时刻写进 `last-use` / 保留表——且新增保留表必须接入正常结束、`reset` 和异常清理路径（同时须知 Python 的 `except Exception` 兜不住进程 `SIGKILL` 或跨 rank NCCL 卡死）。
3. **名词不能当实现：`publish / finished ≠ verifier / accept`**：
   - `wan_cell.py` 的 `finished` 是整 chunk 结束后的输出字典，`kv.publish` 只是写槽登记，`retain` 是跨请求历史保留策略，没有一个承担逐 token 验收职责；
   - 真正落地早退至少要**新建四类契约**：(1) 逐 token verifier 与已接受 clean 草稿的独立锁定（阻止 `FlowEuler.advance` 继续改写已接受位置）；(2) active 逻辑索引贯通（覆盖 QKV、Attention、原坐标 scatter 回全网格残差、Cross-Attn、FFN、unembed 与跨 PP 传输——只缩 Attention 不缩 QKV/FFN 省不出整层算力）；(3) mixed-age 冻结 KV 继承与引用延寿清理；(4) 把重组定稿的 chunk 送进全量 clean pass。
   - 此外，因为本路径默认非流式输出，最后 noisy step 的内部 `on_finished` 回调**绝不等于用户可见首帧时间（TTFF）**。

---

## 三、QuantSparse 定向拆解：量化 × 稀疏的超加误差与 SSAR 隐藏账

再把目光转向 [QuantSparse](https://arxiv.org/abs/2509.23681)（低比特线性投影 + 稀疏注意力 + 残差补偿）。它给系统工程最值钱的三个教训，恰恰藏在“把两个已经成熟的近似叠在一起”的接缝处：

### 1. 耦合误差放大与 MSAD 校准的真实形状

很多人以为“我只量化了 Q/K/V 线性投影，注意力本体依然保持高精度计算，所以量化和稀疏互不干扰”。事实恰恰相反：高精度注意力算子只能忠实计算它收到的量化输入，而稀疏掩码删掉大部分候选位置后会对剩余分数重新做 softmax 归一化，把微小的打分扰动成倍放大。`[论文]` Appendix F / Table 8 在 Wan2.1-1.3B（W4A8、40% 注意力密度）下测得注意力 MSE：
- 仅量化：`0.216`；
- 仅稀疏：`0.134`；
- 朴素直接叠加：**`0.685`**（约两者之和的 **`1.96×`**）。

为此论文设计了 **MSAD（多尺度注意力蒸馏）** 在块级 PTQ 校准阶段（20 条生成样本、每 Transformer block 15 epoch，不重训主干权重，但仍有优化校准成本——`[论文]` 报告校准耗时从普通 PTQ 的 `2.57 h` 增至 `2.60 h`，`+1.1%` 是**校准时间增量而非推理延迟**）监督注意力分布。读 MSAD 公式时有一个极易看反的维度坑：
- **全局分支**：先沿序列对 $Q, K$ 按步长 $s$ 做平均池化，构造 $\lceil L/s\rceil \times \lceil L/s\rceil$ 粗粒度图（不是先算完整 $L \times L$ 再缩）；
- **局部分支**：挑出 $k$ 个显著 **query 行**，同时**保留全部 $L$ 个 key 列**，形状是 **$k \times L$** 而非 $k \times k$（如果把 key 也砍成 $k$ 列，每个 query 的 softmax 候选集合与归一化分母都会被扭曲）。

### 2. SSAR 残差补偿：不是 rank-16 整表，更不能免验证外推到 3 步链

SSAR（二阶稀疏注意力残差补偿）把参考步的完整注意力输出与量化稀疏输出之差记为一阶残差 $R_{\text{ref}} = O_{\text{full}}(\text{ref}) - O_{s,q}(\text{ref})$（形状 `[B, L, D]`），再取相邻时刻残差变化量的 top-16 SVD 分量作二阶修正 $\tilde{D}_{\text{ref}}$，合并成**单份缓存张量** $C_{\text{ref}} = R_{\text{ref}} + \tilde{D}_{\text{ref}}$。复用期间直接计算 $\hat{O}(t) = O_{s,q}(t) + C_{\text{ref}}$：
- **三项常见误读**：只有二阶修正项取了低秩，**一阶残差 $R_{\text{ref}}$ 仍是稠密的**，合并成单份张量不代表整张缓存是 rank-16；复用期间 $C_{\text{ref}}$ **不逐步累加、不乘 $(t - t_{\text{ref}})$**；它补偿的是注意力输出，**不是自回归 KV Cache**。
- **周期均值账与刷新峰值**：假设简化模型基线每步 `100 ms`（非注意力 `20 ms` + 完整注意力 `80 ms`），即使稀疏注意力理想降到 `0 ms`，每 `5` 步做一次全量刷新（普通步 `20 ms`、刷新步仍需 `100 ms`），`5` 步总计 `180 ms`，周期均值 **`36 ms`**（加速上限 `2.78×`），而且**刷新步甚至可能比基线单步更慢**（若刷新步既跑稀疏又补跑完整注意力，就变成 `120 ms`）。绝不能把最快非刷新单步当平均延迟。
- **步数外推与基线口径红线**：`[论文]` 单卡 A800、Wan2.1-14B、50 步下报告总耗时：FP16 `4031 s` → W4A8 `3425 s` → QuantSparse 15% `2315 s`。相对已有 W4A8 的增量加速是 **`1.48×`**（`1.74×` 是相对全精度）；若继续硬叠 SageAttention + TeaCache 虽能降到 `1629 s`，但 VQA 从 `90.73` 跌到 `86.24`，组合远非免费无损。更重要的是，**50 步实验的 `interval = 5` 绝不能免验证照搬到 CausVid 的 3 步链**——总共只有 3 个 noisy step，根本凑不够刷新摊销周期，且少步去噪每步轨迹跃变剧烈，残差近似极易失稳。

---

## 四、固定负载总对账：显存账、PCIe 光速下限与不可相乘铁律

现在把 Speculative Forcing 和 QuantSparse 一起放回第二章那条固定的 2-rank CausVid Wan 路径，算清三笔硬账（`[估算]`，`BF16 = 2 B`，`1 GiB = 2^{30}` B，30 层均分两卡即每 rank 15 层）：

### 1. 静态显存账（不计权重、激活、工作区与 VAE）

假设每层原 KV 池预分配 `10` 个整 chunk 版本槽（K+V 合计 `2` 份），若再给每层常驻一份全 shape `[1, 9360, 1536]` 的 BF16 补偿张量：

| 项目（单 rank 15 层） | 计算式（bytes） | 单 rank 占用 | 双 rank 合计 |
| :--- | :--- | ---: | ---: |
| 原 KV 池（每层 10 槽 × K/V） | $15 \times 10 \times 2 \times 9360 \times 1536 \times 2$ | `8.034 GiB` | `16.068 GiB` |
| 新增全层 SSAR 补偿（常驻假设） | $15 \times 9360 \times 1536 \times 2$ | **`0.402 GiB`**（`411.3 MiB`） | `0.803 GiB` |
| 两项静态合计 | — | `8.435 GiB` | `16.871 GiB` |

注意两个极易算错的常识点：**第一**，缩减 active Query 本身**不会自动缩减**已经预分配好的 10 槽 KV 池，也不会把全 shape 补偿自动砍小；**第二**，KV 池里调用 `pool.release(key)` 只是逻辑归还槽位，不等于底层物理显存释放给 CUDA allocator。

### 2. CPU Offload 的光速下限：为什么 `0.1 GiB` 双缓冲藏不住？

如果为了省下这 `0.402 GiB/rank` 显存，把 15 层补偿全卸载到 CPU，只在 GPU 上留 `0.1 GiB` 双缓冲逐层预取，会发生什么？**驻留容量看同时放多少，带宽成本看每步总共搬多少**——双缓冲能做流水重叠，但**绝不能取消每步必须搬进 GPU 的总字节数**！

按有效 PCIe H2D 带宽 `16 GiB/s`、单个非刷新步 GPU 计算耗时 `20.0 ms` 算光速下限：

$$T_{\text{H2D}} = \frac{0.4017\;\text{GiB}}{16\;\text{GiB/s}} \approx 0.0251\;\text{s} = \mathbf{25.1\;\text{ms}} > 20.0\;\text{ms}$$

搬运下限已经直接超过 GPU 计算耗时，哪怕理想流水线零同步开销，PCIe H2D 仍会反客为主成为关键路径瓶颈，每步至少暴露出 **`5.1 ms`** 的搬运墙。

![为什么 40% × 15% ≠ 6% 与 CPU Offload 双缓冲光速下限](non-multiplicative-ledger.svg)

*图 2：上：为什么单项加速比不能直接相乘（`40% × 15% ≠ 6%`），真实路径受全量 clean pass、非注意力计算、verifier 与刷新开销共同封顶。下：单 rank `0.402 GiB` 补偿在 `16 GiB/s` 下的 `25.1 ms` 搬运下限直接超过 `20.0 ms` GPU 计算，双缓冲藏不住。*

### 3. 加速比的正确写法

回到开篇的 RFC：两个单项各自相对同一基线的加速倍数，**永远不能直接相乘**（只有同一条件下的条件增量比才可连乘）。正确做法必须按目标负载重算整条关键路径：

$$T_{\text{total}} = T_{\text{unopt}} + T_{\text{opt}} + T_{\text{verify/reorder}} + T_{\text{refresh/comp}} + T_{\text{comm/sync, exposed}} + T_{\text{decode}}$$

并同时核查耦合项：量化与稀疏改变了早退 verifier 的输入分布，而 active token 集合动态变化又会打乱补偿张量的索引对齐——两者叠加必须在目标路径上重新校准并实测。

---

## 五、精确 Top-K 底座的工程边界：FlashTopK 接入异步推理的四个暗坑

无论是稀疏注意力还是长上下文检索，底层都绕不开 Top-$k$ 筛选。对读 [`Tencent-Hunyuan/FlashTopK`](https://github.com/Tencent-Hunyuan/FlashTopK/tree/090902abad86e5bb3324519124a680122fff91a1)（冻结提交 `090902ab`，`[源码]`）的“采样门槛 → 上界剪枝/自适应扫描 → 精确恢复”架构，能摸清把一个独立精确算子接进 SGLang / vLLM 异步热路径时最容易踩的**四个系统暗坑**：

### 1. 精确性的两条硬底线（两个“看起来很聪明”的错误微调）

设每行要选精确 Top-$k$（`k = 2048`），总 key 数 `L = 131072`，每行候选缓冲区容量 `C = 16384`，假设分数互异且无浮点误差：
- **绝不能“凑够 `k` 个达标就提前停扫”**：用采样门槛 $\tau$ 扫 key 时，即使已经攒满 `2048` 个满足 $s \ge \tau$ 的 key，未扫描的尾部没有任何分数上界保证，真正的 Top-1 完全可能藏在后面，提前停扫必然漏解。
- **绝不能“缓冲区已存 `C > k` 个就豁免溢出恢复”**：扫完全部 key 后若某行共有 `22,000` 个满足 $s \ge \tau$，缓冲区只存下了前 `16,384` 个（虽然是 `k` 的 8 倍）。因为缓冲区是按扫描顺序截断而非按大小维护有序堆，被丢弃的 `5,616` 个达标 key 里完全可能藏着真正的 Top-1！

因此精确恢复必须由**双条件**守护（满足任一即触发）：**(a) 不足**（达标候选 `< min(k, window)`）或 **(b) 溢出**（总达标候选 `> C`）。实现采用分层恢复：`<= 64` 个异常行逐行恢复；超过 `64` 行则对**当前这一次恢复调用的全部行**分块重算——如果外层已经把 `4096` 行请求切成 `8` 片 `Q_chunk = 512` 顺序调用，第 1 片有 `80` 行溢出，重算的只是当前切片的 **`512` 行**，不应误说成整条 `4096` 行请求全部重算。

### 2. 上界剪枝的真实成本：8 行组并集与自适应阈值

对省略的正权 head，源码通过非负投影 $q_h = \alpha q_j + u$ 加保守余量构造分数上界，跳过确定进不了门槛的 key；通过上界的 key 仍会做完整算分，确保不改变同分确定性语义（分数降序、同分下标升序）。但系统成本有两个反直觉细节：
- `refine` 按 **8 query 行组**执行，真实计算成本取决于组内 8 行保留 key 的**并集**，而不是单行平均保留率；
- 默认少于 `131072` keys 直接走扫描（更长时设备端估计选路），且扫描不等于必须在 HBM 物化整张 `[Q, L]` 稠密分数矩阵（`4096 × 131072 × 4 B = 2 GiB`）。

### 3. 长生命周期 `Selector` 的高水位显存与 CUDA Graph 陷阱

按 `C = 16384`、每候选（分数 + 下标）`8 B` 口算，**仅候选缓冲区**占用：
- `Q = 4096` 时为 `512 MiB`；
- `Q = 2048` 时为 `2048 × 16384 × 8 B = 256 MiB`（约 `268.44 MB`）。

这里埋着一个经典的生命周期错觉：**把单次调用的 `Q` 从 `4096` 减半到 `2048`，复用中的长生命周期 `Selector` 总峰值工作区会自动减半吗？答案是不会。** 一方面，`Selector` 的 workspace 按**历史最大 shape 单调增长（高水位只扩不缩）**；另一方面，arena 是在采样、候选、恢复分数之间按 `max` 复用并包含内部 scores 与恢复空间下限。

把同一条规律反过来推，就会撞上 **CUDA Graph 接入坑**：如果上线前只在 `Q = 512` 下预热并录制了 Graph，线上突然打进 `Q = 2048`，高水位扩容会触发工作区重新分配与潜在首次编译，直接打破 CUDA Graph 的静态地址假设、诱发 Graph 失效或 recapture——**必须在 Graph 录制前按规划最大容量完整预热实际路径**。

### 4. 隐式 Host Sync 与端到端整理税

最后两条接入检查同样不能漏：
- **禁止在异步热路径读回设备计数**：`last_info.bad_rows` 存放在设备侧，如果在每次 forward 末尾顺手把它转成 Python `int` 上报监控，会悄悄注入一次 **GPU → CPU Host Sync**，直接打断异步发射并在 CUDA Graph 中违例；
- **把重排整理算进端到端**：本版本仅替换同义 ReLU indexer 打分（$\text{scale}\cdot\sum_h w_h \operatorname{ReLU}(q_h\cdot k)$），要求连续 indexer keys，**不原生支持 paged KV**。若接入框架需要先 gather 重排，看一笔极简串行账就知道有多危险：原请求 `20 ms`（含选择 `4 ms`），新选择压到 `2 ms` 却引入 `3 ms` 整理，总延迟反而升到 **`21 ms`（慢了 5%）**。

---

## 六、上线前的三道验收门禁

把整篇账本收束成一份可执行的评审清单——任何把上述机制单用或组合接入真实推理引擎的 PR，必须逐项跨过下面三道门，**CPU 小张量单测与单算子微基准均不能替代**：

| 门禁维度 | 必须覆盖的最小验收项 |
| :--- | :--- |
| **1. 功能与生命周期** | ① `A = N` 全 active 与同量化/稀疏无早退基线在容差内等价；② `A = 0` 全 accepted 下锁定 clean 草稿不被 `sampler.advance` 改写；③ `0 < A < N` 混合态下 active 读到本步新 KV 与合法冻结 KV、原坐标 scatter 不污染锁定草稿；④ 跨 chunk 全量 clean 刷新供下一 chunk 正确消费；⑤ 请求正常结束、`reset`、异常退出后保留表清空且空闲槽无泄漏（`SIGKILL` / 跨 rank 故障需独立容错验证） |
| **2. 生成质量与校准** | 在真实目标权重、代表性提示词与多 chunk 长时序下重新校准（或给出迁移有效性证据），覆盖普通与高速运动分层场景，分别核验量化、稀疏、早退单项及组合的漂移与 verifier 稳定性 |
| **3. 目标硬件端到端性能** | 在目标多卡同负载下拆账实测：总 DiT 时间、最慢刷新步尾部延迟、完整请求耗时、**真实用户可见首帧（TTFF）**、显存峰值、跨 rank 通信/重排税、FlashTopK 恢复率与 Graph 零 Host Sync |

归根到底，视频扩散推理优化从来不是比谁在 PPT 上把几个百分数乘得更小，而是看清**哪些计算不可省、哪些状态必须活着、哪条总线先撞墙**——账本算对了，剩下的工程才不会白干。
