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
  // CI runner 上没有 Times New Roman，回退到 Libertinus Serif
  font: ("Times New Roman", "Libertinus Serif"),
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

#set text(size: 10.3pt)
#set par(leading: 0.66em, spacing: 0.76em)
#set list(spacing: 0.52em, body-indent: 0.5em)
#show heading.where(level: 2): it => block(above: 1.08em, below: 0.52em, sticky: true)[
  #set text(fill: rgb("#26428b"), size: 1.08em, weight: "bold")
  #smallcaps(it.body)
  #v(-0.55em)
  #line(length: 100%, stroke: 0.9pt)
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
- *Full-FP8 Three-Tier Multi-Resolution Sparse Attention (Algorithm Co-design)*: Proposed Refine / Skim / Skip sparse attention for #link("https://arxiv.org/abs/2611.27336")[Zing-1.0 (arXiv:2611.27336)], combining high-precision block-mean + zero-mean FP8 residual decomposition with virtual-mean second-order Jensen conservation for numerical stability; introduced near-square 2D tiling, sort-free total-variance routing (eliminating global sorting), and zero-rerotation Query inverse-temporal alignment via 3D RoPE $"SO"(2)$ orthogonal adjointness
- *Self-Contained Compressed KV Pool & Hopper SM90 Kernels (Kernel–System Co-design)*: Built a three-tier compressed KV pool with conflict-free Wavefront in-place eviction compaction (*44.3%* memory savings vs. standard BF16 KV, *62.0%* vs. multi-granularity BF16); implemented zero-transpose pure `QGMMA.E4M3` CuTe / Triton kernels on Hopper SM90 with zero register spills, achieving *1.57x–1.63x* steady-state full-window speedup over BF16 Dense and *1.46x–1.85x* over Triton baselines (cosine *>0.9999*)
- *Disaggregated Streaming Serving & Zero-Recapture CUDA Graphs*: Engineered multi-GPU heterogeneous disaggregated pooling across encoding, denoising, and VAE decoding to offload decode post-processing and remove backbone stalls (*+7.3%* steady-state throughput, *-7.3%* denoiser chunk latency); eliminated dynamic projection overhead via offline modulation tables (freeing \~#strong[24 GiB] weight memory/GPU) and enabled stable *zero-recapture, zero-error* CUDA Graph replay under sequence parallelism through device-side sliding-window addressing, deferred KV eviction, and generational pool draining
- *System Profiling & Low-Precision Fusion Co-design*: Delivered Hopper SM90 native FP8 compute routing, fused normalization-modulation-quantization kernels, and FlashAttention SplitKV metadata reuse across the streaming backbone; published an in-depth technical article codifying the algorithm-hardware dual-ledger methodology (#link("https://yiwen-cai.github.io/notes/diffusion/three-tier-fp8-sparse-attention/")[yiwen-cai.github.io/notes/diffusion/three-tier-fp8-sparse-attention/])

#block(breakable: false)[
#work(
  title: "AI Infra Intern (LLM Inference Scheduling & High-Performance Kernels)",
  location: "Beijing, China",
  company: "Tencent Hunyuan AI Infra",
  dates: dates-helper(start-date: "Jul 2026", end-date: "Sep 2026"),
)
- *LLM & Multimodal Inference Scheduling*: Optimized scheduling paths and profiled end-to-end runtime bottlenecks for online *Hy4* and *HunyuanImage* serving, supporting numerical parity and production integration of new-architecture operators
- *Blackwell Attention, MoE & Low-Precision Kernels*: Developed BF16 paged KV attention prefill, MoE kernels, block-wise NVFP4 GEMM, W4A8, group-wise MXFP8 quantization, and fused activation-quantization kernels on Blackwell GPUs for compute and memory efficiency
- *Open-Source Operator Ecosystem*: Maintained the high-performance operator repository #link("https://github.com/Tencent/hpc-ops")[Tencent/hpc-ops] and upstreamed selected operator and serving optimizations into the *vLLM* main branch
]

#pagebreak()

== Open-Source Contributions & Projects

#block(breakable: false)[
#generic-one-by-two(
  left: [*#link("https://github.com/sgl-project/sglang-omni/pull/3782")[SGLang-Omni]* (PR \#3782 Merged; Issues \#2941 P3.6 / P7.4, \#3583) · _Algorithm–Infra Co-design_],
  right: [Nov 2026],
)
- *Full-Duplex Speech Async Speculative Overlap (PR \#3782)*: Resolved cross-step write-after-write hazards under dual-stream asynchronous overlap across the multi-stage speech pipeline (Audio Encoder → Thinker → Talker → Code2Wav) via per-request 2-deep deques, non-final chunked-prefill filtering, stream synchronization hooks, and decode-retraction cleanup while removing forced synchronous fallback; achieved *1.25x–1.46x* E2E speedup (*16.7%–39.0%* lower p95 latency) on H100 at low-to-medium concurrency (`c1–c32`), eliminating text throughput regressions and passing forced-retraction stress verification
- *Dual-AR Speech Speculative Decoding Design & Lossless Falsification (Roadmap P3.6, Adopted by Maintainers)*: Profiled Qwen3-TTS E2E bottlenecks (dual-AR accounts for *>85%*) and trained lightweight inner/outer drafters; established a dual-dimension *No-Go* architectural verdict for lossless speculation from deep residual codebook entropy (*>5.2 bits*) and cross-frame bidirectional causal locks (*85.44%* single-step outer primary-code acceptance, collapsing to *\~1.01 frames/round* joint lossless advancement), preventing wasted community engineering effort
]

#block(breakable: false)[
#generic-one-by-two(
  left: [*#link("https://github.com/vllm-project/vllm-omni/pull/10246")[vLLM-Omni]*: Hy-Nomas Streaming Video Inference (PR \#10246 Merged) · _Inference Systems & Compilation_],
  right: [Nov 2026],
)
- *Step/Chunk-Level Caching & Regional Compilation*: Hoisted repeatedly constructed attention plans, camera parameters, and RoPE caches out of the multi-layer DiT (Hy-Nomas) loop to step/chunk scope to remove blocking synchronizations; isolated dynamic KV history boundaries for `torch.compile` regional compilation with cache invalidation and exception rollback while preserving default eager compatibility
- *Numerical Parity & Performance Validation*: Verified numerical parity and zero-sync execution on H100 GPUs; reduced SP1 / SP2 steady-state denoising step latency by *20.8% / 12.1%* in real-shape H100 microbenchmarks
]

#block(breakable: false)[
#generic-one-by-two(
  left: [*10th Huawei ICT Competition China Finals* (Huawei) · _National 1st Prize & Best Operator Migration Award_],
  right: [Apr 2026],
)
- Ranked 8th among 64 university teams in preliminaries and 3rd among 16 finalists for *National First Prize*, winning the competition-wide *Best Operator Migration Optimization Award* as sole developer
- Adapted Qwen3.5 on the xllm inference engine with GDN linear attention and MTP speculative decoding, diagnosing and fixing KV Cache memory anomalies to unlock 32k-token serving (#link("https://github.com/yiwen-cai/xllm-ictfinal")[xllm-ictfinal]); built a Triton fused normalization kernel with multi-row program mapping and bucketed scheduling achieving *19.28x* speedup over PyTorch (#link("https://github.com/yiwen-cai/fused_add_rmsnorm_kernel")[fused_add_rmsnorm_kernel])
]

#block(breakable: false)[
#generic-one-by-two(
  left: [*#link("https://yiwen-cai.github.io")[Public Technical Blog & Cross-Platform Systems Research]* · _First-Principles AI Infra Research_],
  right: dates-helper(start-date: "2025", end-date: "Present"),
)
- *Video Diffusion & Low-Precision Sparse Inference*: Authored long-form first-principles articles on the three-tier full-FP8 sparse attention algorithm-hardware dual ledger and streaming video diffusion acceleration ledgers, deriving architectural trade-offs quantitatively from memory bandwidth, register pressure, and numerical bounds
- *Heterogeneous Serving Engines & Cross-Platform Trade-offs*: Analyzed the DeepInfer state/time/determinism tri-ledger alongside GPU vs. Ascend NPU programming models, on-chip memory hierarchies, and communication stacks to codify reusable performance attribution methodologies
]

#block(breakable: false)[
#generic-one-by-two(
  left: [*#link("https://github.com/yiwen-cai/fastGNN")[FastGNN]* · _Full-Batch GNN Training System_],
  right: [May 2026],
)
- Built a full-batch GNN training system on H100 Tensor Cores with a custom sparse operator backend (Voltrix block-sparse SpMM, Fused3S sparse attention, Rabbit node reordering), delivering *1.8x–3.3x* E2E speedup over DGL / PyG
]

#block(breakable: false)[
#generic-one-by-two(
  left: [*#link("https://github.com/yiwen-cai/cuda-gemm")[cuda-gemm]* · _High-Performance GPU Kernels_],
  right: [Jun 2025],
)
- Implemented 8 progressive FP32 / FP16 CUDA GEMM kernels from scratch (Shared Memory Tiling, bank-conflict avoidance, double buffering, `cp.async`, and WMMA), reaching *95.1%* of cuBLAS on SGEMM and *213 TFLOPS* on HGEMM with Nsight Compute / Systems profiling
]

== Awards

#generic-one-by-two(
  left: [*10th Huawei ICT Competition China Finals* · _National 1st Prize & Best Operator Migration Award_],
  right: [Apr 2026],
)

#generic-one-by-two(
  left: [*BUPT University-Level Scholarship* (Freshman, Sophomore & Junior Years)],
  right: [2023 – 2025],
)

== Skills

- *Programming Languages*: Python, C/C++, CUDA, Triton, CuTe, Rust, Go
- *Systems & Tooling*: PyTorch, SGLang, vLLM, CUDA Graph, `torch.compile`, Nsight Compute / Systems
- *Research Directions*: AI Inference Systems & Scheduling, Algorithm–Infra Co-design (Algorithm–Kernel–System Optimization), Multimodal & Video Generation Acceleration, Distributed & High-Performance Computing
