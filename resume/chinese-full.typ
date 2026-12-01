#import "@preview/basic-resume:0.2.3": *

#let name = "蔡逸文"
#let location = "北京，中国"
#let email = "caiyiwen.cs@foxmail.com"
#let github = "github.com/yiwen-cai"
#let phone = "(+86) 189-2876-9793"
#let personal-site = "yiwen-cai.github.io"
#let zhihu = "zhihu.com/people/cywww-14"
#let zhihu-url = "https://www.zhihu.com/people/cywww-14/"

#show: resume.with(
  author: name,
  location: location,
  email: email,
  phone: phone,
  accent-color: "#26428b",
  // 按 glyph 逐个回退：西文走 Libertinus Serif（typst 内置，CI 与本机都有），
  // 中文走 Noto Serif CJK SC（CI 由 fonts-noto-cjk 提供），Songti SC 兜住本机 macOS 预览。
  font: ("Libertinus Serif", "Noto Serif CJK SC", "Songti SC"),
  paper: "us-letter",
  author-position: center,
  personal-info-position: center,
)

#v(-0.45em)
#align(center)[
  #(
    link("https://" + github)[#github],
    link("https://" + personal-site)[#personal-site],
    link(zhihu-url)[#zhihu],
  ).join("  |  ")
]

#set text(size: 10.4pt)
#set par(leading: 0.70em, spacing: 0.80em)
#set list(spacing: 0.52em, body-indent: 0.5em)
#show heading.where(level: 2): it => block(above: 1.08em, below: 0.52em, sticky: true)[
  #set text(fill: rgb("#26428b"), size: 1.08em, weight: "bold")
  #smallcaps(it.body)
  #v(-0.55em)
  #line(length: 100%, stroke: 0.9pt)
]

== 教育经历

#edu(
  institution: "北京邮电大学（BUPT）",
  location: "北京，中国",
  dates: dates-helper(start-date: "Sep 2026", end-date: "Jun 2029"),
  degree: "硕士学位（推免），计算机技术（ParCIS 实验室，导师：李士刚 教授）",
)

#edu(
  institution: "北京邮电大学（BUPT）",
  location: "北京，中国",
  dates: dates-helper(start-date: "Sep 2022", end-date: "Jun 2026"),
  degree: "学士学位，计算机科学与技术",
)
- GPA: 3.76 / 4.0 · 均分: 89.37 / 100.0 · 排名: 59 / 389 (15.16%) · 英语: CET6 552 / 710

== 实习经历

#work(
  title: "AI Infra 实习生（Algorithm–Infra Co-design & 视频生成推理优化）",
  location: "北京，中国",
  company: "北京踊跃智能（Loopit）",
  dates: dates-helper(start-date: "Oct 2026", end-date: "Present"),
)
- *全 FP8 三档多分辨率稀疏注意力算法（Algorithm Co-design）*: 面向 #link("https://arxiv.org/abs/2611.27336")[Zing-1.0（arXiv:2611.27336）] 实时长程视频扩散模型，提出 Refine / Skim / Skip 三档稀疏注意力，结合高精度块均值 + FP8 零均值残差分解与虚拟均值二阶 Jensen 守恒保障数值稳定；采用 2D 近方阵切块与全方差无排序路由省去全局排序开销，并利用 3D RoPE $"SO"(2)$ 正交伴随性实现滑窗零重旋 Query 逆时间对齐
- *三档自包含压缩 KV 池与 Hopper SM90 内核（Kernel–System Co-design）*: 构建三档自包含压缩 KV 池与无冲突 Wavefront 原地驱逐压缩，显存较标准 BF16 KV 省 *44.3%*、较多粒度 BF16 方案省 *62.0%*；在 Hopper SM90 落地零转置纯 `QGMMA.E4M3` CuTe / Triton 内核，零寄存器溢出，单卡稳态全窗算子较 BF16 Dense 提速 *1.57x–1.63x*、较 Triton 基线提速 *1.46x–1.85x*（余弦相似度 *>0.9999*）
- *端到端流式推理系统解耦与零重捕获 CUDA Graph*: 推进编码、去噪与 VAE 解码的多 GPU 异构分离池化部署，将解码与后处理卸载至独立节点消除主干阻塞，稳态吞吐提升 *7.3%*、去噪主干块耗时降低 *7.3%*；以离线调制预计算表消除动态投影开销（单卡释放约 #strong[24 GiB] 调制权重显存），结合设备端滑窗元数据寻址、跨块延迟 KV 淘汰与分代图池排空策略，实现序列并行跨滑窗#strong[零重捕获、零误差] CUDA Graph 稳定重放
- *系统性能剖析与低比特融合协同*: 围绕流式视频主干完成 Hopper SM90 原生 FP8 计算路由、归一化-调制-量化融合算子与 FlashAttention SplitKV 元数据复用优化，并公开发表技术长文沉淀算法-硬件双账本方法论（#link("https://yiwen-cai.github.io/notes/diffusion/three-tier-fp8-sparse-attention/")[yiwen-cai.github.io/notes/diffusion/three-tier-fp8-sparse-attention/]）

#block(breakable: false)[
#work(
  title: "AI Infra 实习生（LLM 推理框架调度与高性能算子优化）",
  location: "北京，中国",
  company: "腾讯混元 AI Infra 部",
  dates: dates-helper(start-date: "Jul 2026", end-date: "Sep 2026"),
)
- *LLM 与多模态推理框架调度及性能分析*: 围绕混元旗舰模型 *Hy4* 与生图模型 *HunyuanImage* 的在线推理服务，参与推理框架调度路径优化与性能瓶颈剖析，支撑新架构算子在推理引擎中的精度对齐与工程落地
- *Blackwell 注意力、MoE 与低比特算子研发*: 面向新一代 Blackwell GPU 开发 BF16 分页注意力 Prefill、MoE 核心算子，以及 NVFP4 块级矩阵乘、W4A8、分组 MXFP8 量化与融合激活量化等算子，优化低比特计算与访存效率
- *开源算子生态交付*: 参与维护开源高性能算子仓 #link("https://github.com/Tencent/hpc-ops")[Tencent/hpc-ops]，推动部分算子与推理优化贡献合入 *vLLM* 主干分支
]

#pagebreak()

== 开源贡献与项目经验

#block(breakable: false)[
#generic-one-by-two(
  left: [*#link("https://github.com/sgl-project/sglang-omni/pull/3782")[SGLang-Omni]*（PR \#3782 已合入；Issue \#2941 P3.6 / P7.4、\#3583）· _Algorithm–Infra Co-design_],
  right: [Nov 2026],
)
- *全双工语音异步投机解码重叠（PR \#3782）*: 解决多阶段语音推理流水线（Audio Encoder → Thinker → Talker → Code2Wav）双流异步重叠下的跨步覆写竞态，设计请求级双深双端队列、非末块分块预填充过滤、流同步钩子与解码撤回清理，移除投机解码强制同步回退；H100 中低并发（`c1–c32`）下多模态语音生成端到端提速 *1.25x–1.46x*（p95 延迟降低 *16.7%–39.0%*），消除文本吞吐倒退并通过强制撤回压力验证
- *双层自回归语音模型投机解码算法设计与无损证伪（Roadmap P3.6，获 Maintainer 采纳）*: 剖析 Qwen3-TTS 端到端瓶颈（双层 AR 占 *>85%*）并训练内外两路轻量草稿器，从深层残差码本高熵（*>5.2 bits*）与跨帧双向因果锁双维度确立无损投机的 *No-Go* 架构定论（外层单步主码接受率 *85.44%*，联合无损推进退化至 *\~1.01 帧/轮*），避免社区无效投入
]

#block(breakable: false)[
#generic-one-by-two(
  left: [*#link("https://github.com/vllm-project/vllm-omni/pull/10246")[vLLM-Omni]*：Hy-Nomas 流式视频推理优化（PR \#10246 已合入）· _推理系统与编译优化_],
  right: [Nov 2026],
)
- *步/块级元数据复用与区域编译*: 将流式视频 DiT（Hy-Nomas）多层循环中重复构造的注意力计划、相机参数与 RoPE 缓存提升至步/块级复用以消除层间同步阻塞；隔离动态 KV 历史边界接入 `torch.compile` 区域编译，补齐缓存失效与异常回滚机制并保持默认行为兼容
- *数值对齐与性能验证*: 在单卡与双卡 H100 上通过数值对齐与零同步测试；真实形状微基准下，缓存复用与区域编译使 SP1 / SP2 稳态去噪步延迟分别降低 *20.8% / 12.1%*
]

#block(breakable: false)[
#generic-one-by-two(
  left: [*第十届华为 ICT 大赛全国总决赛挑战赛*（华为）· _全国一等奖 & 最高算子迁移优化奖_],
  right: [Apr 2026],
)
- 在 64 支高校队伍中排名第 8 进决赛、决赛 16 强总排名第 3 获#strong[全国一等奖]，作为唯一开发者获全场#strong[最高算子迁移优化奖]
- 基于 xllm 完成 Qwen3.5 推理适配，实现 GDN 线性注意力与 MTP 投机采样，排查修复 KV Cache 显存异常并打通 32k 长序列推理（#link("https://github.com/yiwen-cai/xllm-ictfinal")[xllm-ictfinal]）；自研 Triton 融合归一化算子采用多行程序映射与分档调度，较 PyTorch 提速 *19.28x*（#link("https://github.com/yiwen-cai/fused_add_rmsnorm_kernel")[fused_add_rmsnorm_kernel]）
]

#block(breakable: false)[
#generic-one-by-two(
  left: [*#link("https://yiwen-cai.github.io")[公开技术博客与跨平台系统研究]*（yiwen-cai.github.io）· _AI Infra 第一性原理研究_],
  right: dates-helper(start-date: "2025", end-date: "Present"),
)
- *视频扩散与低比特稀疏推理专题*: 撰写发布三档全 FP8 稀疏注意力算法-硬件双账本、流式视频扩散加速账本等长文，从物理带宽、寄存器压力与数值守恒界定量推导系统设计取舍
- *异构推理引擎与跨平台硬件对比*: 系统剖析 DeepInfer 状态/时间/确定性三本账，以及 GPU 与昇腾 NPU 在算子编程模型、片上内存层次与通信栈上的硬件权衡，沉淀可复用的性能归因方法论
]

#block(breakable: false)[
#generic-one-by-two(
  left: [*#link("https://github.com/yiwen-cai/fastGNN")[FastGNN]* · _全图 GNN 训练系统_],
  right: [May 2026],
)
- 面向 H100 Tensor Core 构建全图 GNN 训练框架与自定义稀疏计算后端（Voltrix 块稀疏 SpMM、Fused3S 稀疏注意力、Rabbit 节点重排），端到端较 DGL / PyG 提速 *1.8x–3.3x*
]

#block(breakable: false)[
#generic-one-by-two(
  left: [*#link("https://github.com/yiwen-cai/cuda-gemm")[cuda-gemm]* · _GPU 高性能计算内核_],
  right: [Jun 2025],
)
- 从零实现 8 阶段 FP32 / FP16 CUDA GEMM 内核（渐进引入 Shared Memory Tiling、避免 Bank Conflict、双缓冲、`cp.async` 异步拷贝与 WMMA），SGEMM 达 cuBLAS *95.1%*、HGEMM 达 *213 TFLOPS*，附 Nsight Compute / Systems 性能剖析
]

== 荣誉奖项

#generic-one-by-two(
  left: [*第十届华为 ICT 大赛全国总决赛挑战赛* · _全国一等奖、最高算子迁移优化奖_],
  right: [Apr 2026],
)

#generic-one-by-two(
  left: [*北京邮电大学校级奖学金*（大一、大二、大三学年）],
  right: [2023 – 2025],
)

== 专业技能

- *编程语言*: Python, C/C++, CUDA, Triton, CuTe, Rust, Go
- *系统与工具*: PyTorch, SGLang, vLLM, CUDA Graph, `torch.compile`, Nsight Compute / Systems
- *研究方向*: AI 推理系统与调度、Algorithm–Infra Co-design（算法–算子–系统协同优化）、多模态与视频生成加速、分布式高性能计算
