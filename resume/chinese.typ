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
  // CI 由 fonts-noto-cjk 提供思源黑体；本机缺字库时用苹方预览。
  font: ("Noto Sans CJK SC", "PingFang SC"),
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

#set text(size: 10pt)
#set par(leading: 0.80em, spacing: 0.70em)
#set list(spacing: 0.48em, body-indent: 0.48em)
#show heading.where(level: 2): it => block(above: 0.96em, below: 0.50em, sticky: true)[
  #set text(fill: rgb("#26428b"), size: 1.06em, weight: "bold")
  #smallcaps(it.body)
  #v(-0.55em)
  #line(length: 100%, stroke: 0.85pt)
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
- *长程视频注意力与 KV 压缩*: 为降低 #link("https://arxiv.org/abs/2611.27336")[Zing-1.0] 长程视频推理的注意力计算与 KV 显存开销，设计三档全 FP8 稀疏注意力与压缩 KV 池，并实现 Hopper 内核。稳态全窗算子较 BF16 稠密基线快 *1.57×–1.63×*；KV 布局核算较标准 BF16 节省 *44.3%*（#link("https://yiwen-cai.github.io/notes/diffusion/three-tier-fp8-sparse-attention/")[技术博客]）
- *流式推理服务与 CUDA Graph*: 推进编码、去噪与 VAE 解码分离部署，并卸载后处理，稳态吞吐提升 *7.3%*；将滑窗元数据寻址移到设备端，使序列并行跨滑窗复用 CUDA Graph，无需重新捕获

#v(4pt)
#work(
  title: "AI Infra 实习生（LLM 推理框架调度与高性能算子优化）",
  location: "北京，中国",
  company: "腾讯混元 AI Infra 部",
  dates: dates-helper(start-date: "Jul 2026", end-date: "Sep 2026"),
)
- *LLM 与多模态推理框架调度及性能分析*: 围绕混元旗舰模型 *Hy4* 与生图模型 *HunyuanImage* 的在线推理服务，参与推理框架调度路径优化与性能瓶颈剖析，支撑新架构算子在推理引擎中的精度对齐与工程落地
- *多模态 Prefill Attention*: 在 Blackwell 上用 CuTe 实现 BF16 分页 KV 注意力，支持变长图文序列与混合掩码；按查询头分组复用 KV 读取，将中间结果留在寄存器。另开发 MoE、NVFP4/W4A8 GEMM 和 MXFP8 量化算子
- *开源算子生态交付*: 参与维护开源高性能算子仓 #link("https://github.com/Tencent/hpc-ops")[Tencent/hpc-ops]，推动部分算子与推理优化贡献合入 *vLLM* 主干分支

== 开源贡献与项目经验

#generic-one-by-two(
  left: [*#link("https://github.com/vllm-project/vllm-omni/pull/10246")[vLLM-Omni]*：Hy-Nomas 流式视频推理（PR \#10246 已合入）],
  right: [Nov 2026],
)
- 按去噪步复用注意力计划和 RoPE 缓存，隔离动态 KV 以接入区域编译；独立 H100 微基准中，SP1 / SP2 稳态单步去噪延迟分别降低 *20.8% / 12.1%*

#v(4pt)
#generic-one-by-two(
  left: [*#link("https://github.com/sgl-project/sglang-omni/pull/3782")[SGLang-Omni]*：全双工语音推理（PR \#3782 已合入）],
  right: [Nov 2026],
)
- *全双工语音异步投机解码*: 隔离请求级中间状态并清理撤回请求，消除双流覆写竞态；H100 上 MMSU 语音生成在 2–32 并发下吞吐为基线的 *1.25×–1.40×*，p95 延迟下降 *16.7%–39.0%*
- *#link("https://github.com/sgl-project/sglang-omni/issues/3583")[Qwen3-TTS 无损投机评估]*：训练并评测两路草稿器，发现内层接受率不足以获得加速，并与维护者确认跨帧依赖阻止外层跳过前向计算

#v(4pt)
#generic-one-by-two(
  left: [*第十届华为 ICT 大赛全国总决赛挑战赛*（华为）· _全国一等奖 & 最高算子迁移优化奖_],
  right: [Apr 2026],
)
- 64 队第 8 进决赛、16 强总第 3 获#strong[全国一等奖]，唯一开发者获全场#strong[最高算子迁移优化奖]；完成 xllm 下 Qwen3.5 线性注意力与 MTP 投机适配并修复 KV Cache 异常打通 32k 序列（#link("https://github.com/yiwen-cai/xllm-ictfinal")[xllm-ictfinal]），Triton 融合归一化算子较 PyTorch 提速 *19.28x*（#link("https://github.com/yiwen-cai/fused_add_rmsnorm_kernel")[fused_add_rmsnorm_kernel]）

== 专业技能与荣誉

- *编程语言与工具*: Python, C/C++, CUDA, Triton, CuTe, Rust, Go；PyTorch, SGLang, vLLM, CUDA Graph, `torch.compile`, Nsight Compute / Systems
- *研究方向*: AI 推理系统与调度、Algorithm–Infra Co-design（算法–算子–系统协同）、多模态与视频生成加速、分布式计算
- *荣誉奖项*: 校级奖学金（2023–2025）；华为 ICT 大赛全国一等奖（Apr 2026）
