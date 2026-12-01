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

#set text(size: 10pt)
#set par(leading: 0.64em, spacing: 0.70em)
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
- *全 FP8 三档稀疏注意力与压缩 KV 池（Co-design）*: 面向 #link("https://arxiv.org/abs/2611.27336")[Zing-1.0（arXiv:2611.27336）] 实时视频扩散模型，提出 Refine / Skim / Skip 三档稀疏注意力（2D 分块、全方差无排序路由、3D RoPE 正交伴随零重旋）与压缩 KV 池（显存较标准 BF16 省 *44.3%*、较多粒度方案省 *62.0%*）；Hopper SM90 零转置 CuTe/Triton 内核零寄存器溢出，稳态算子较 BF16 Dense 提速 *1.57x–1.63x*、较 Triton 提速 *1.46x–1.85x*（余弦 *>0.9999*，#link("https://yiwen-cai.github.io/notes/diffusion/three-tier-fp8-sparse-attention/")[技术博客]）
- *流式推理系统解耦与 CUDA Graph*: 推进编码、去噪与 VAE 解码的多 GPU 异构分离部署并卸载后处理，稳态吞吐提升 *7.3%*、去噪主干块耗时降低 *7.3%*；结合离线调制查表（单卡释放约 #strong[24 GiB] 调制权重显存）、设备端滑窗元数据寻址与分代图池排空策略，实现序列并行跨滑窗#strong[零重捕获、零误差] CUDA Graph 稳定重放

#work(
  title: "AI Infra 实习生（LLM 推理框架调度与高性能算子优化）",
  location: "北京，中国",
  company: "腾讯混元 AI Infra 部",
  dates: dates-helper(start-date: "Jul 2026", end-date: "Sep 2026"),
)
- *LLM 与多模态推理框架调度及性能分析*: 围绕混元旗舰模型 *Hy4* 与生图模型 *HunyuanImage* 的在线推理服务，参与推理框架调度路径优化与性能瓶颈剖析，支撑新架构算子在推理引擎中的精度对齐与工程落地
- *Blackwell 注意力、MoE 与低比特算子研发*: 面向新一代 Blackwell GPU 开发 BF16 分页注意力 Prefill、MoE 核心算子，以及 NVFP4 块级矩阵乘、W4A8、分组 MXFP8 量化与融合激活量化等算子，优化低比特计算与访存效率
- *开源算子生态交付*: 参与维护开源高性能算子仓 #link("https://github.com/Tencent/hpc-ops")[Tencent/hpc-ops]，推动部分算子与推理优化贡献合入 *vLLM* 主干分支

== 开源贡献与项目经验

#generic-one-by-two(
  left: [*#link("https://github.com/sgl-project/sglang-omni/pull/3782")[SGLang-Omni]*（PR \#3782 已合入；Issue \#2941 P3.6 / P7.4、\#3583）· _Algorithm–Infra Co-design_],
  right: [Nov 2026],
)
- *全双工语音异步投机重叠（PR \#3782）*: 以请求级双端队列、流同步钩子与撤回清理消除多阶段流水线双流重叠覆写竞态，移除同步回退；H100 中低并发语音生成端到端提速 *1.25x–1.46x*（p95 降 *16.7%–39.0%*），消除文本吞吐倒退
- *双层自回归语音无损投机证伪（Roadmap P3.6，获 Maintainer 采纳）*: 剖析 Qwen3-TTS 瓶颈（双层 AR 占 *>85%*）并训练内外两路轻量草稿器，从残差码本高熵（*>5.2 bits*）与跨帧因果锁双维度确立无损投机 *No-Go* 定论

#generic-one-by-two(
  left: [*#link("https://github.com/vllm-project/vllm-omni/pull/10246")[vLLM-Omni]*：Hy-Nomas 流式视频推理优化（PR \#10246 已合入）· _推理系统与编译优化_],
  right: [Nov 2026],
)
- 将流式视频 DiT 层循环内重复构造的注意力计划与 RoPE 缓存提升至步级复用消除同步阻塞，隔离动态 KV 边界接入 `torch.compile` 区域编译；H100 微基准使 SP1 / SP2 去噪步延迟分别降低 *20.8% / 12.1%*

#generic-one-by-two(
  left: [*第十届华为 ICT 大赛全国总决赛挑战赛*（华为）· _全国一等奖 & 最高算子迁移优化奖_],
  right: [Apr 2026],
)
- 64 队第 8 进决赛、16 强总第 3 获#strong[全国一等奖]，唯一开发者获全场#strong[最高算子迁移优化奖]；完成 xllm 下 Qwen3.5 线性注意力与 MTP 投机适配并修复 KV Cache 异常打通 32k 序列（#link("https://github.com/yiwen-cai/xllm-ictfinal")[xllm-ictfinal]），Triton 融合归一化算子较 PyTorch 提速 *19.28x*（#link("https://github.com/yiwen-cai/fused_add_rmsnorm_kernel")[fused_add_rmsnorm_kernel]）

== 专业技能与荣誉

- *编程语言与工具*: Python, C/C++, CUDA, Triton, CuTe, Rust, Go；PyTorch, SGLang, vLLM, CUDA Graph, `torch.compile`, Nsight Compute / Systems
- *研究方向*: AI 推理系统与调度、Algorithm–Infra Co-design（算法–算子–系统协同）、多模态与视频生成加速、分布式计算
- *荣誉奖项*: 校级奖学金（2023–2025）；华为 ICT 大赛全国一等奖（Apr 2026）
