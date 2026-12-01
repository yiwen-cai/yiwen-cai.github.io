#import "@preview/basic-resume:0.2.3": *

#let name = "Cai Yiwen"
#let location = "Beijing, China"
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
  // CI 使用 Source Sans 3 静态字库；本机缺字库时回退到 Libertinus Serif。
  font: ("Source Sans 3", "Libertinus Serif"),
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

#set text(size: 9.8pt)
#set par(leading: 0.76em, spacing: 0.64em, justify: false)
#set list(spacing: 0.44em, body-indent: 0.48em)
#show heading.where(level: 2): it => block(above: 0.90em, below: 0.46em, sticky: true)[
  #set text(fill: rgb("#26428b"), size: 1.06em, weight: "bold")
  #smallcaps(it.body)
  #v(-0.85em)
  #line(length: 100%, stroke: 0.85pt)
]

== Education

#edu(
  institution: "Beijing University of Posts and Telecommunications (BUPT)",
  location: "Beijing, China",
  dates: dates-helper(start-date: "Sep 2026", end-date: "Jun 2029"),
  degree: "M.Eng. in Computer Technology, Recommended Admission (ParCIS Lab, Advisor: Prof. Shigang Li)",
)

#edu(
  institution: "Beijing University of Posts and Telecommunications (BUPT)",
  location: "Beijing, China",
  dates: dates-helper(start-date: "Sep 2022", end-date: "Jun 2026"),
  degree: "B.Eng. in Computer Science and Technology",
)
- GPA: 3.76 / 4.0 · Grade: 89.37 / 100.0 · Rank: 59 / 389 (15.16%) · English: CET6 552 / 710

== Work Experience

#work(
  title: "AI Infra Intern (Algorithm–Infra Co-design & Video Diffusion Serving)",
  location: "Beijing, China",
  company: "Beijing Yongyue Intelligence (Loopit)",
  dates: dates-helper(start-date: "Oct 2026", end-date: "Present"),
)
- *Full-FP8 Three-Tier Sparse Attention & Compressed KV Pool (Co-design)*: Designed Refine / Skim / Skip sparse attention (2D spatial tiling, sort-free total-variance routing, 3D RoPE orthogonal-adjoint zero-rerotation) and a compressed KV pool (*44.3%* memory savings vs. standard BF16, *62.0%* vs. multi-granularity BF16) for #link("https://arxiv.org/abs/2611.27336")[Zing-1.0 (arXiv:2611.27336)]\; implemented zero-transpose Hopper SM90 CuTe/Triton kernels with zero register spills, speeding up steady-state full-window attention *1.57x–1.63x* vs. BF16 Dense and *1.46x–1.85x* vs. Triton (cosine *>0.9999*, #link("https://yiwen-cai.github.io/notes/diffusion/three-tier-fp8-sparse-attention/")[Tech Blog])
- *Disaggregated Streaming Serving & CUDA Graphs*: Disaggregated encoding, denoising, and VAE decoding across GPUs (*+7.3%* steady-state throughput, *-7.3%* denoiser chunk latency); combined offline modulation tables (freeing \~#strong[24 GiB] weight memory/GPU), sliding-window addressing, and pool draining for *zero-recapture, zero-error* CUDA Graph replay under SP

#v(4pt)
#work(
  title: "AI Infra Intern (LLM Inference Scheduling & High-Performance Kernels)",
  location: "Beijing, China",
  company: "Tencent Hunyuan AI Infra",
  dates: dates-helper(start-date: "Jul 2026", end-date: "Sep 2026"),
)
- *LLM & Multimodal Inference Scheduling*: Optimized scheduling paths and profiled end-to-end runtime bottlenecks for online *Hy4* and *HunyuanImage* serving, supporting numerical parity and production integration of new-architecture operators
- *Blackwell Attention, MoE & Low-Precision Kernels*: Developed BF16 paged KV attention prefill, MoE kernels, block-wise NVFP4 GEMM, W4A8, group-wise MXFP8, and fused activation-quantization kernels on Blackwell GPUs for compute/memory efficiency
- *Open-Source Operator Ecosystem*: Maintained the high-performance operator repository #link("https://github.com/Tencent/hpc-ops")[Tencent/hpc-ops] and upstreamed selected operator and serving optimizations into the *vLLM* main branch

== Open-Source Contributions & Projects

#generic-one-by-two(
  left: [*#link("https://github.com/sgl-project/sglang-omni/pull/3782")[SGLang-Omni]* (PR \#3782 Merged; Issues \#2941 P3.6 / P7.4, \#3583) · _Algorithm–Infra Co-design_],
  right: [Nov 2026],
)
- *Full-Duplex Speech Async Speculative Overlap (PR \#3782)*: Eliminated dual-stream WAW races in multi-stage speech pipelines via per-request deques, stream-sync hooks, and retraction cleanup while removing sync fallback; achieved *1.25x–1.46x* E2E speedup on H100 (p95 *16.7%–39.0%* lower) and fixed text throughput regressions
- *Dual-AR Speech Lossless Speculation Falsification (Roadmap P3.6, Adopted by Maintainers)*: Profiled Qwen3-TTS bottlenecks (dual-AR *>85%*) and trained lightweight inner/outer drafters, proving a dual-dimension *No-Go* verdict from deep residual entropy (*>5.2 bits*) and cross-frame causal locks

#v(4pt)
#generic-one-by-two(
  left: [*#link("https://github.com/vllm-project/vllm-omni/pull/10246")[vLLM-Omni]*: Hy-Nomas Streaming Video Inference (PR \#10246 Merged) · _Inference Systems & Compilation_],
  right: [Nov 2026],
)
- Hoisted attention plans and RoPE caches out of the streaming video DiT loop to step scope to remove sync stalls, and isolated dynamic KV boundaries for `torch.compile` regional compilation; reduced SP1 / SP2 denoising latency by *20.8% / 12.1%* on H100

#v(4pt)
#generic-one-by-two(
  left: [*10th Huawei ICT Competition China Finals* (Huawei) · _National 1st Prize & Best Operator Migration Award_],
  right: [Apr 2026],
)
- Ranked 8th/64 in preliminaries and 3rd/16 in finals for *National First Prize*, winning *Best Operator Migration Optimization Award* as sole developer; adapted Qwen3.5 GDN linear attention and MTP on xllm with KV Cache anomaly fix for 32k context (#link("https://github.com/yiwen-cai/xllm-ictfinal")[xllm-ictfinal]) and achieved *19.28x* speedup over PyTorch with a Triton fused norm kernel (#link("https://github.com/yiwen-cai/fused_add_rmsnorm_kernel")[fused_add_rmsnorm_kernel])

== Skills & Honors

- *Languages & Systems*: Python, C/C++, CUDA, Triton, CuTe, Rust, Go; PyTorch, SGLang, vLLM, CUDA Graph, `torch.compile`, Nsight Compute / Systems
- *Research Directions*: AI Inference Systems & Scheduling, Algorithm–Infra Co-design (Algorithm–Kernel–System Optimization), Multimodal & Video Generation Acceleration, Distributed & High-Performance Computing
- *Honors*: BUPT Scholarship (2023–2025); Huawei ICT Finals 1st Prize (Apr 2026)
