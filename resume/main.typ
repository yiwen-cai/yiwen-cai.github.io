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
- *Long-Context Video Attention & KV Compression*: Designed three-tier FP8 sparse attention and a compressed KV cache for #link("https://arxiv.org/abs/2611.27336")[Zing-1.0] and implemented the Hopper kernel. Steady-state full-window attention ran *1.57×–1.63×* as fast as dense BF16; the KV layout used *44.3% less memory* by byte count (#link("https://yiwen-cai.github.io/notes/diffusion/three-tier-fp8-sparse-attention/")[Technical write-up])
- *Streaming Serving & CUDA Graphs*: Split encoding, denoising, and VAE decoding across GPUs and offloaded postprocessing, improving steady-state throughput by *7.3%*; moved sliding-window metadata addressing onto the GPU to reuse CUDA Graphs across windows under sequence parallelism without recapture

#v(4pt)
#work(
  title: "AI Infra Intern (LLM Inference Scheduling & High-Performance Kernels)",
  location: "Beijing, China",
  company: "Tencent Hunyuan AI Infra",
  dates: dates-helper(start-date: "Jul 2026", end-date: "Sep 2026"),
)
- *LLM & Multimodal Inference Scheduling*: Optimized scheduling paths and profiled end-to-end runtime bottlenecks for online *Hy4* and *HunyuanImage* serving, supporting numerical parity and production integration of new-architecture operators
- *Multimodal Prefill Attention*: Built a Blackwell BF16 paged-KV kernel in CuTe with variable-length image-text sequences and hybrid masks; reused KV reads via GQA packing and kept intermediates in registers. Also developed MoE, NVFP4/W4A8 GEMM, and MXFP8 quantization kernels
- *Open-Source Operator Ecosystem*: Maintained the high-performance operator repository #link("https://github.com/Tencent/hpc-ops")[Tencent/hpc-ops] and upstreamed selected operator and serving optimizations into the *vLLM* main branch

== Open-Source Contributions & Projects

#generic-one-by-two(
  left: [*#link("https://github.com/vllm-project/vllm-omni/pull/10246")[vLLM-Omni]*: Hy-Nomas Streaming Video Inference (PR \#10246 Merged)],
  right: [Nov 2026],
)
- Reused attention plans and RoPE caches across layers and isolated dynamic KV for regional compilation. In separate H100 microbenchmarks, steady-state denoising step latency fell by *20.8% at SP1* and *12.1% at SP2*

#v(4pt)
#generic-one-by-two(
  left: [*#link("https://github.com/sgl-project/sglang-omni/pull/3782")[SGLang-Omni]*: Full-Duplex Speech Inference (PR \#3782 Merged)],
  right: [Nov 2026],
)
- *Async Speculative Decoding for Speech*: Fixed cross-stream write races through per-request state isolation and retraction cleanup. On H100, MMSU speech throughput reached *1.25×–1.40×* baseline at concurrency 2–32, with *16.7%–39.0%* lower p95 latency
- *#link("https://github.com/sgl-project/sglang-omni/issues/3583")[Qwen3-TTS Lossless Speculation]*: Trained and tested two drafters; found insufficient inner-loop acceptance for speedup and confirmed with maintainers that cross-frame dependencies prevented skipping outer-loop forward passes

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
