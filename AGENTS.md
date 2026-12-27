# Agent instructions: FaceFusion Modal T4 optimization

## Mission

Optimize **[target: at least 1.1x faster than current; aim for 1.2x, with at
least 95% of the current visual quality]** for a **T4 GPU on Modal**.

There are no implementation-level restrictions: CUDA, Triton, C, C++, PTX,
CUTLASS, custom extensions, graph/kernel fusion, and related low-level
techniques are all allowed. The agent is free to write custom kernels,
TensorRT plugins, CUDA Graph paths, fused operators, or other low-level code
when that is the best measured solution. Maintainability, reproducibility,
correctness, and visual-quality validation still apply; there is no
implementation-level shortcut restriction.

If the evidence shows that a proposed optimization is not feasible on T4, stop
that line of work and document the result. Do not keep accumulating speculative
kernels or random configuration trials. A stop decision must include the
hypothesis, relevant profiler evidence, attempted implementation or reason it
was rejected, exact benchmark command, measured result, visual-quality result,
and the hardware/software limitation or other reason the target is not
reachable. Update `docs/t4-tensorrt-profiling-analysis.md` or add a focused
`docs/t4-optimization-stop-report.md` before moving to an unrelated idea.

## Repository and scope

- Worktree: `/Users/yuvraj/Desktop/facefusion_fast`
- Repository: `https://github.com/kan06avni/facefusion`
- Pinned source commit used for the benchmark: `5659164e45ce855fb187ba3c1797b5b6af622b18`
- Run the repository's `facefusion.py` implementation directly. Do not replace the benchmark with a custom inference loop.
- T4 is the sole optimization, deployment, benchmark, profiling, and performance-comparison target. All Modal work for this project must use T4 unless the user explicitly overrides this instruction. Do not launch A100, L4, or another GPU type. Do not describe A100 or L4 results as current project results.

## Required benchmark configuration

These settings are a contract. Do not substitute a model, input, resolution,
provider option, detector, mask, selector, encoder, cycle count, or warm/cold
mode when comparing against the README.

Use the README benchmark workload exactly:

- input: `.assets/examples/target-240p.mp4`
- resolution: 240p
- mode: warm
- cycles: 5
- provider: CUDA and TensorRT
- device ID: 0
- execution threads: 8
- processor: `face_swapper`
- face swapper model: `hyperswap_1c_256`
- detector: `retinaface`, 640x640, score 0.5
- landmarker score: 0.5
- mask blur: 0.7
- mask padding: `20 16 0 16`
- mask type: `box`
- selector: `many`, `left-right`
- reference distance: 0.6
- temp frames: PNG
- output: `libx264`, quality 99, preset `ultrafast`, AAC audio

The command intentionally relies on these repository defaults where the README
does not spell them out. Keep them unchanged:

- face landmarker model: `2dfan4`
- face occluder model: `xseg_1`
- face parser model: `bisenet_resnet_34`
- face-swapper batching: `auto`
- face-swapper TensorRT acceleration: enabled by default
- face-swapper TensorRT maximum batch: 64
- face tracking: enabled; detection interval 6, max missed 2, minimum points 12, match IoU 0.35
- streaming pipeline: enabled
- video memory strategy: `strict`
- reference face position: 0; reference frame number: 0

For the benchmark, use `hyperswap_1c_256` exactly. `hyperswap_1a_256` is used
only by the sample E2E smoke test and is not a valid substitute for benchmark
comparisons.

The clean detached T4 command is the canonical benchmark command:

```bash
FACEFUSION_MODAL_GPU=T4 \
FACEFUSION_BENCHMARK_PROVIDERS=cuda,tensorrt \
modal run --detach modal_app.py::readme_benchmarks
```

For a provider-isolated run, set `FACEFUSION_BENCHMARK_PROVIDERS=cuda` or
`tensorrt`. When running multiple ad-hoc Modal Apps in parallel, also set a
unique `FACEFUSION_MODAL_APP_SUFFIX` to avoid web-function label collisions.

### Parallel Modal experiment policy

It is encouraged to launch up to **six detached Modal Apps in parallel** when
that materially shortens a planned optimization investigation. Parallel work
must be hypothesis-driven, reproducible, and isolated; it must not become
random hit-and-trial.

Before launching a batch:

1. State the optimization hypothesis and the code/configuration variable it
   changes.
2. Keep the README workload, T4 GPU type, model, provider, resolution,
   warmup, cycle count, and quality settings identical across the batch.
3. Give every App a unique `FACEFUSION_MODAL_APP_SUFFIX`, a unique run label,
   and an isolated output/artifact directory. Never let concurrent jobs write
   the same output file, profiling run directory, or mutable cache entry.
4. Define the expected signal, the comparison baseline, and the stopping rule
   before submitting the jobs.

Use parallel Apps for logically distinct candidates or controlled A/B variants,
not for repeated guesses. Keep the batch at six Apps or fewer, submit only
after checking that the variants are safe to run concurrently, and record the
App IDs, source revision, settings, logs, benchmark results, and artifacts for
each candidate. A candidate is not accepted from one noisy run: rerun the
winner with the canonical clean detached T4 benchmark and perform the visual-
quality check before claiming a speedup.

## Detached Modal workflow and reusable runners

The reusable runners are already implemented in `modal_app.py`; do not create
a second benchmark loop or an ad-hoc remote inference script. Modal's
`modal run --detach` starts an ephemeral App and keeps it running after the
local terminal disconnects. It prints an App ID. Use `modal app logs` after the
App finishes instead of continuously polling. `modal deploy` is the persistent
UI deployment and does not need `--detach`.

Reference the official [Modal run CLI](https://modal.com/docs/cli/latest/run),
[Modal App CLI](https://modal.com/docs/cli/latest/app), and
[Modal deploy CLI](https://modal.com/docs/cli/latest/deploy) documentation if
the CLI syntax changes.

Always set `FACEFUSION_MODAL_GPU=T4` explicitly. The current Python module has
an older A100 default for backward compatibility, so omitting this environment
variable is a configuration error for current work.

One-time setup and validation:

```bash
modal volume create facefusion-fast-models --version 2
modal run modal_app.py::prepare_assets
FACEFUSION_MODAL_GPU=T4 modal run modal_app.py::health_check
```

Persistent T4 UI deployment:

```bash
FACEFUSION_MODAL_GPU=T4 modal deploy modal_app.py
```

Detached README benchmark, using the exact five-cycle warm workload:

```bash
FACEFUSION_MODAL_GPU=T4 \
FACEFUSION_BENCHMARK_PROVIDERS=cuda,tensorrt \
modal run --detach modal_app.py::readme_benchmarks
```

Provider-isolated runs:

```bash
FACEFUSION_MODAL_GPU=T4 \
FACEFUSION_BENCHMARK_PROVIDERS=cuda \
modal run --detach modal_app.py::readme_benchmarks

FACEFUSION_MODAL_GPU=T4 \
FACEFUSION_BENCHMARK_PROVIDERS=tensorrt \
modal run --detach modal_app.py::readme_benchmarks
```

Detached profiling runs:

```bash
FACEFUSION_MODAL_GPU=T4 \
modal run --detach modal_app.py::pytorch_profile

FACEFUSION_MODAL_GPU=T4 \
modal run --detach modal_app.py::nsight_systems_profile
```

Detached sample smoke test, when the deployment/runtime needs an end-to-end
check rather than a benchmark comparison:

```bash
FACEFUSION_MODAL_GPU=T4 \
modal run --detach modal_app.py::sample_e2e_test
```

Run PyTorch Profiler first. Run Nsight only after the stage summary identifies
a stage worth investigating. Both functions enforce T4 and TensorRT, use the
exact README request, perform the warmup internally, and commit artifacts to
`facefusion-fast-profiles`.

After submitting a detached job:

```bash
modal app list
modal app logs <app-id> --tail 1000
```

Use `modal app logs <app-id> -f` only when live output is genuinely needed.
Stop a deliberately abandoned job with `modal app stop --yes <app-id>`.
Do not stop a healthy detached benchmark just because the local terminal is no
longer attached.

For parallel experiments, give each App a unique suffix and keep the
optimization variant explicit:

```bash
FACEFUSION_MODAL_GPU=T4 \
FACEFUSION_MODAL_APP_SUFFIX=-fastpath \
FACEFUSION_BENCHMARK_PROVIDERS=tensorrt \
modal run --detach modal_app.py::readme_benchmarks

FACEFUSION_MODAL_GPU=T4 \
FACEFUSION_MODAL_APP_SUFFIX=-nosync \
FACEFUSION_BENCHMARK_PROVIDERS=tensorrt \
modal run --detach modal_app.py::readme_benchmarks
```

Use no more than six such Apps at once. Do not run variants that can build or
mutate the same TensorRT cache concurrently unless the cache has already been
prebuilt or the variants have isolated cache Volumes/paths. Never reuse the
same suffix, output path, profile run directory, or mutable artifact directory.
The profiler functions generate UUID-qualified run directories; benchmark
variants still need unique App labels and must be checked for shared-cache
safety before launch.

### Existing runners and what they do

- `modal_app.py::prepare_assets` downloads and hash-validates the default model
  set, then commits `facefusion-fast-models`.
- `modal_app.py::health_check` validates the CUDA, CuPy, ONNX Runtime, model,
  and CLI runtime on the assigned T4.
- `modal_app.py::sample_e2e_test` runs a real sample GPU inference using
  `hyperswap_1a_256`; it is a smoke test, not the README benchmark.
- `modal_app.py::readme_benchmarks` runs the repository's `facefusion.py
  benchmark` command with `_readme_benchmark_args()`. That helper is the
  canonical benchmark argument list; reuse it rather than copying a partial
  command.
- `modal_app.py::pytorch_profile` captures `pytorch_trace.json`, operator and
  stage summaries, logs, and a checksum manifest.
- `modal_app.py::nsight_systems_profile` captures the `.nsys-rep` report,
  Nsight stats log, stage summary, logs, and checksum manifest. The checked-in
  local artifact also has a SQLite export for offline analysis; it was exported
  from the preserved `.nsys-rep` after download.
- `modal_app.py::visual_quality_check` compares headless T4 outputs on the
  exact README 240p workload (`tensorrt` vs `cuda` FP32 reference) and reports
  PSNR, SSIM, and MAE across all 270 frames.
- `modal_app.py::ab_benchmark` runs unmodified upstream `kan06avni/facefusion`
  behavior (`FACEFUSION_HOST_OPT=0`) and our fork's optimized behavior
  (`FACEFUSION_HOST_OPT=1`) back-to-back in fresh subprocesses on the exact
  same physical GPU/CPU container.
- `modal_app.py::ab_repeated_benchmark` is the **mandatory speedup-validation
  protocol**: it runs `N` alternating same-container paired 5-cycle trials
  (`B→O`, `O→B`, `B→O`, ..., default `N=5` per container across 2 containers =
  10 paired trials / 50+50 cycles) comparing baseline (`kan06avni/facefusion`
  `5659164e`) against our fork's optimized branch, eliminating cloud host/clock
  variance, first-build vs cache-reuse confounding, and first-run OS page-cache
  bias.
- `facefusion/benchmarker.py` owns warmup and measured-cycle behavior. Do not
  replace it with a custom timing loop.
- `facefusion/profiler.py` is opt-in through `FACEFUSION_PROFILE=1`; it owns
  stage ranges, PyTorch trace export, and NVTX ranges.

The local trace artifacts and analysis are listed in the profiler section
below. There is no separate benchmark shell script to maintain; the commands
above are the tested invocation forms for the existing Modal runners.

## Verified benchmark facts and T4 reference policy

The README reports 49.54 relative FPS for CUDA and 93.86 relative FPS for
TensorRT. Its benchmark section does not record the original GPU or cloud
provider. Do not invent that provenance. Operationally, use the completed
Modal T4 run as the comparison reference for all future optimization work. The
T4 result is the closest measured match to the README, so do not switch
benchmark GPUs or spend time inferring the README hardware unless the user
explicitly asks for provenance research.

Verified T4 first-build baseline results on the same workload (unmodified commit `5659164e`, recorded immediately after initial TRT engine build):

| Provider | Average | Fastest | Slowest | Relative FPS |
| --- | ---: | ---: | ---: | ---: |
| CUDA | 5.53 s | 5.51 s | 5.57 s | 48.83 |
| TensorRT | 3.00 s | 2.94 s | 3.15 s | 90.01 |

Verified **Tier 2 (dynamic-batch `hyperswap_1c_256.onnx` + opt-level-5 TRT FP16 + 3-stage overlapped pipeline) alternating same-container A/B results** (`modal_app.py::ab_repeated_benchmark`, `cpu=2`, 5 alternating `B→O`/`O→B` pairs = 25 baseline + 25 optimized cycles per App, baseline = `kan06avni/facefusion` `5659164e`):

| GPU | Provider | Batch | Modal App ID | Baseline (`B=1`) | Tier 2 Optimized | True Paired Speedup Mean (Median) | Range | Win Rate |
| --- | --- | ---: | --- | --- | --- | ---: | --- | ---: |
| **T4** | **TensorRT** | **B=4** | `ap-8rNGaDICDJLxjO7f693rmv` | 2.452 s (2.450 s med) / 110.20 FPS | **1.890 s (1.890 s med) / 142.93 FPS** | **1.297× (1.297×)** | 1.286×–1.308× | **5/5** |
| T4 | TensorRT | B=8 | `ap-Fd6QM0SLStUfJCET255eE2` | 3.042 s (3.030 s med) / 88.77 FPS | 2.644 s (2.610 s med) / 102.26 FPS | **1.152× (1.176×)** | 1.086×–1.226× | **5/5** |
| **T4** | **CUDA** | **B=8** | `ap-ffNzUn3MRFftZZpa8CYnAd` | 6.284 s (6.280 s med) / 42.97 FPS | **5.608 s (5.450 s med) / 48.30 FPS** | **1.124× (1.149×)** | 1.014×–1.156× | **5/5** |
| **L4** | **TensorRT** | **B=8** | `ap-bB5jhXOOLsLsglbYlO6L6l` | 1.820 s (1.820 s med) / 148.41 FPS | **1.548 s (1.540 s med) / 174.51 FPS** | **1.176× (1.186×)** | 1.143×–1.194× | **5/5** |
| **A100-40GB** | **TensorRT** | **B=8** | `ap-TlhJk3U1Fzvr4WLk7MRasM` | 1.206 s (1.190 s med) / 223.71 FPS | **0.830 s (0.820 s med) / 325.58 FPS** | **1.457× (1.426×)** | 1.362×–1.549× | **5/5** |

Visual quality (`modal_app.py::visual_quality_check`, `ap-fbWOYEmIAcWIRypOqb10hB`):
- `tensorrt_dynbatch_b4` vs unmodified `cuda_fp32_ref` across all 270 frames: **53.20 dB PSNR, 0.99718 SSIM (99.72%), 0.191 MAE** (higher fidelity than `tensorrt_b1_opt` at 53.13 dB / 99.71%).
- Production defaults in `facefusion/inference_manager.py` and `facefusion/core.py`: `FACEFUSION_DYNBATCH=1` enabled by default for `TensorrtExecutionProvider` (`B=4` auto-selected on `sm75` T4, `B=8` on `sm80+` A100/L4), and disabled by default for `CUDAExecutionProvider` (opt-in via `FACEFUSION_DYNBATCH_CUDA=1` for T4 CUDA) to avoid cuDNN dynamic-batch regression on A100 CUDA (`0.392×` in `ap-TlhJk3U1Fzvr4WLk7MRasM`).

Verified **Tier 1 (host-only, `B=1`) 10-trial alternating same-container A/B results on A100-40GB**
(`modal_app.py::ab_repeated_benchmark`, `cpu=2`, 2 independent containers
`ap-dj3FGAbYrl1AnI74qOdkFE` and `ap-gK6bGVLhznxB0aq9apaBka`, 5 alternating
`B→O`/`O→B` pairs each = **50 baseline cycles + 50 optimized cycles** per
provider, baseline = `kan06avni/facefusion` `5659164e`, optimized = our
`t4-tensorrt-opt` branch):

| Provider | Baseline (`HOST_OPT=0`) Mean ± SD (Median) | Optimized (`HOST_OPT=1`) Mean ± SD (Median) | True Paired Speedup Mean (Median) | Range | Win Rate |
| --- | --- | --- | ---: | --- | ---: |
| CUDA | 1.585 ± 0.048 s (1.575 s) / 170.46 ± 5.08 FPS | 1.453 ± 0.049 s (1.445 s) / 185.88 ± 6.05 FPS | **1.091× (1.094×)** | 1.017×–1.169× | 10/10 |
| **TensorRT** | 1.222 ± 0.052 s (1.220 s) / 221.38 ± 9.65 FPS | **1.093 ± 0.009 s** (1.090 s) / **247.02 ± 2.04 FPS** | **1.118× (1.118×)** | 1.055×–1.195× | 10/10 |

Verified **single-trial same-container warm cache-reuse A/B results** across T4, L4, and A100 (`modal_app.py::ab_benchmark`, TensorRT, 240p, 5 warm cycles):

| GPU | CPU | Modal App ID | Baseline (`HOST_OPT=0`) | Optimized (`HOST_OPT=1`) | Same-Container Speedup |
| --- | ---: | --- | --- | --- | ---: |
| T4 | 1 | `ap-b0vVX81xX2RPpCEJbmgEfn` | 2.43 s / 111.12 FPS | 2.42 s / 111.36 FPS | **1.002×** (GPU-bound) |
| T4 | 2 | `ap-Wz7Eun2QGf5s94srQ6K49g` | 2.64 s / 102.36 FPS | 2.60 s / 103.75 FPS | **1.014×** (GPU-bound) |
| L4 | 1 | `ap-rtVM9n03uTkHizTHSYwrco` | 1.69 s / 159.81 FPS | 1.65 s / 163.27 FPS | **1.022×** (GPU-bound) |
| L4 | 2 | `ap-62cYfUxfdCkAc6ks1V7TdW` | 1.85 s / 145.79 FPS | 1.81 s / 149.52 FPS | **1.026×** (GPU-bound) |

**Mandatory measurement policy**:
- Always benchmark baseline (`kan06avni/facefusion` `5659164e`, NOT stock FaceFusion 3.5.1 and NOT README numbers) against our fork's optimized branch using **alternating multi-trial same-container A/B** (`modal_app.py::ab_repeated_benchmark`, >= 5–10 paired 5-cycle trials).
- Never claim a speedup from a single run, from comparing separate containers, or from comparing a warm cache-reuse run against an initial first-build run. (On A100, single-trial A/B inflated TensorRT to `1.287×` due to first-run OS page-cache effects and separate Apps inflated it to `1.456×` due to host jitter; the true 10-trial alternating A/B speedup is **`1.118×`** on TensorRT and **`1.091×`** on CUDA, with 5.8× lower latency jitter.)
- **Only realistic path for further lossless speedup on T4 and L4** (without INT8 quantization or visual-quality loss): **rewrite `hyperswap_1c_256.onnx` for dynamic batch (`B=4/8`) + rebuild an opt-level-5 TensorRT FP16 engine + pipelined cross-frame batching** (overlapped CPU decode/warp ‖ GPU TRT batch ‖ CPU paste/encode). Host-only optimizations have reached their Amdahl's Law floor on T4 (`2.285 s` merged GPU kernels) and L4; see `docs/t4-optimization-stop-report.md`. Visual quality is **99.71% SSIM (53.09 dB PSNR)** vs FP32 CUDA reference (`ap-lGAa0CMOqfSkTbjn8L3ERf`).

Reference summary:

| Provider | Original T4 first-build | Warm cache-reuse T4 A/B | 10-trial alternating A100-40GB A/B |
| --- | --- | --- | --- |
| CUDA | 5.53 s / 48.83 FPS | 5.48–5.54 s / 1.010× (stopped) | 1.585 s → 1.453 s (**1.091×**, 10/10 wins) |
| TensorRT | 3.00 s / 90.01 FPS | 2.43–2.64 s / 1.002–1.014× (stopped) | 1.222 s → 1.093 s (**1.118×**, 10/10 wins) |

Use the same latency/FPS metric and five-cycle workload for every comparison.
Do not count profiler-overhead runs as speedup evidence.

For profiling, use the same T4 GPU and the exact TensorRT README workload:

- one warmed request before capture
- TensorRT only unless a comparison run is explicitly requested
- README input, resolution, model, detector, mask, selector, encoder, and
  cycle settings unchanged
- PyTorch Profiler first; use Nsight Systems only after the slow stage is
  identified
- save raw traces, stage summaries, logs, manifests, and checksums to the
  dedicated profiling Volume, not the model/cache Volume

## Existing profiler traces and findings

Both traces are already captured for the exact T4 TensorRT video benchmark.
They are available locally at:

- PyTorch trace: `profiling_artifacts/t4_tensorrt_pytorch/t4-tensorrt-pytorch-20261227T123815Z-35a76872/pytorch_trace.json`
- PyTorch operators: `profiling_artifacts/t4_tensorrt_pytorch/t4-tensorrt-pytorch-20261227T123815Z-35a76872/operator_summary.txt`
- Nsight report: `profiling_artifacts/t4_tensorrt_nsys/t4-tensorrt-nsys-20261227T124346Z-28e6ee16/t4_tensorrt.nsys-rep`
- Nsight SQLite export: `profiling_artifacts/t4_tensorrt_nsys/t4-tensorrt-nsys-20261227T124346Z-28e6ee16/t4_tensorrt.sqlite`

The same artifacts are committed in the Modal profiling Volume
`facefusion-fast-profiles`:

- `t4-tensorrt-pytorch-20261227T123815Z-35a76872/` (baseline PyTorch trace)
- `t4-tensorrt-nsys-20261227T124346Z-28e6ee16/` (baseline Nsight Systems trace)
- `t4-tensorrt-pytorch-20261227T134816Z-851270ee/` (post-optimization PyTorch trace; `crop_preprocessing` -52.9%, `face_tracking` calls -50%)

The detailed analysis is in `docs/t4-tensorrt-profiling-analysis.md`, and the
completed optimization results, Amdahl's Law ceiling (`2.285 s` merged GPU
kernel time vs `2.44 s` wall time), and formal stop decisions (native
`tensorrt_runner.py` micro-batching and CUDA EP) are in
`docs/t4-optimization-stop-report.md`.

TensorRT itself is already using Turing Tensor-Core and Myelin-fused kernels;
there is no single dominant kernel. Do not start with arbitrary kernel rewrites
when the surrounding control flow and synchronization are higher-confidence
targets. Decode/resize, encode, detection, and tracking are too small to be
first-priority targets at 240p. Any optimization must be validated with a clean
five-cycle T4 benchmark and visual-quality comparison before claiming the
1.1–1.2x target.

## Modal and cache layout

- Modal model Volume: `facefusion-fast-models`, Volumes v2
- Modal profiling Volume: `facefusion-fast-profiles`, Volumes v2
- Mounted model root: `/root/facefusion/.assets`
- Models: `/root/facefusion/.assets/models`
- Runtime files: `/root/facefusion/.assets/runtime`
- TensorRT EP cache: `/root/facefusion/.assets/trt-cache`
- Cache environment variable: `FACEFUSION_TRT_CACHE_PATH`
- Cache files are committed in `readme_benchmarks()` before task exit.
- Profiling artifacts are mounted at `/root/facefusion-profiles` and committed
  by `pytorch_profile()` and `nsight_systems_profile()`.

The Volume contains architecture-specific TensorRT artifacts. For current work,
only the `sm75` T4 artifacts are in scope. Older artifacts for other GPU
architectures may remain in the Volume, but they must not be selected, modified,
or used for current benchmarks. Do not delete or rebuild the T4 cache files
unnecessarily. T4 engine files must be reused when the GPU,
TensorRT/ONNX Runtime versions, model files, and execution shapes are
compatible.

### TensorRT cache and kernel-change policy

Yes, the persistent model Volume already contains the T4 TensorRT EP engine and
timing caches under `/root/facefusion/.assets/trt-cache`. `modal_app.py` mounts
`facefusion-fast-models` at `/root/facefusion/.assets`, sets
`FACEFUSION_TRT_CACHE_PATH` to that directory, and commits the Volume at the
end of benchmark/profile jobs. Reuse those caches whenever their compatibility
conditions hold.

Most kernel optimizations do **not** require rebuilding the TensorRT EP cache:

- CUDA kernels for decode, crop, resize, normalization, compositor, temporal
  smoothing, copies, or other code outside the TensorRT graph do not change the
  serialized TensorRT engine. Recompile the extension/image, rerun health and
  correctness checks, and reuse the existing TRT cache.
- CUDA Graph capture changes also do not inherently require an engine rebuild;
  they require a fresh graph capture for the changed runtime path.
- Changing only host scheduling, stream usage, synchronization, memory reuse,
  or duplicate-work control flow does not require an engine rebuild.

Rebuild or invalidate the relevant cache when any of these change:

- the ONNX model or graph, model weights, input/output shapes, dynamic-shape
  profiles, maximum batch, precision, TensorRT plugin, or a TensorRT graph
  fusion/replacement;
- the TensorRT, ONNX Runtime, CUDA runtime, or driver version in a way that
  makes serialized engines incompatible;
- the GPU architecture, such as moving away from T4 `sm75`;
- TensorRT provider options that affect engine construction or tactics.

Keep the old cache until the replacement passes correctness and performance
validation. Build a new cache namespace or isolated Volume for an invalidating
experiment, then commit it only after the candidate is accepted. Do not let
parallel variants build into the same mutable cache directory.

There are two TensorRT paths in this checkout. The persistent path described
above is the ONNX Runtime TensorRT Execution Provider path in
`facefusion/execution.py`. The optional custom wrapper in
`facefusion/tensorrt_runner.py` currently uses a separate relative
`.caches/trt` directory; do not assume those custom-wrapper engine files are
persisted in the model Volume unless a run verifies that path explicitly.

## Optimization audit

The benchmark uses the checked-out optimized repository and its default GPU
path. Confirmed or default-enabled paths include:

- CUDA and TensorRT execution providers
- GPU streaming video pipeline; logs showed `Streaming frames directly through CUDA pipeline`
- default face tracking
- CuPy GPU preprocessing and CUDA I/O binding when runtime conditions permit
- repository ONNX Runtime session optimizations
- ONNX Runtime TensorRT engine and timing caches persisted in the Volume
- repository GPU compositor, temporal smoothing, and seam reuse paths subject to their runtime gates

Do not say that every optional backend is active. `cvcuda` is not installed in
`requirements-modal.txt`, so the repository's PyTorch fallback is used for
that branch. The optional OpenCV NVIDIA Optical Flow path is not verified as
active. `facefusion/tensorrt_runner.py` is present and conditionally attempted,
but the confirmed persistent TensorRT files are ONNX Runtime TensorRT EP
artifacts; the custom wrapper's successful execution was not independently
instrumented.

## Existing changes and tests

The local changes cover Modal deployment integration, GPU runtime
dependencies, persistent ORT TensorRT cache configuration, a decimal-safe
`nvidia-smi` parser, benchmark provider selection, app-label isolation,
opt-in profiling instrumentation, visual-quality validation, and host-side
face-swapper optimizations (LRU-cached static box mask, stat-cached source
file key, float32 + SIMD `cv2.dnn.blobFromImage` crop prep, float32
normalization and `paste_back` blending, early single-face fast-path dispatch,
cached source embedding, and thread-safe inference pool initialization). None
of the repository's face-swap pipeline stages were removed or weakened.

Verified checks:

- Python syntax compilation passed for the changed modules.
- Modal health check passed.
- README sample GPU E2E passed.
- Custom-media test passed on the first 3 seconds of the supplied video using
  the supplied photo; output was a valid 1920x1080, 72-frame, 3-second H.264
  video.
- T4 CUDA and TensorRT benchmark tasks completed successfully.
- T4 profiling entry points are `modal_app.py::pytorch_profile` and
  `modal_app.py::nsight_systems_profile`; both enforce TensorRT and T4.
- Corrected PyTorch capture: `t4-tensorrt-pytorch-20261227T123815Z-35a76872`.
  It includes the actual core streaming loop's decode/resize and encode ranges.
- Completed Nsight Systems capture:
  `t4-tensorrt-nsys-20261227T124346Z-28e6ee16`.
- `pytorch_profile()` writes `pytorch_trace.json`, `operator_summary.txt`,
  `stage_summary.json`, `run.log`, and `manifest.json` to the profiling
  Volume. The Nsight job writes the analogous files plus `.nsys-rep` and
  `nsys_stats.log`.

Primary files:

- `modal_app.py` — Modal image, Volume, health check, E2E test, benchmark, and UI service
- `modal_app.py::_readme_benchmark_args` — canonical README benchmark arguments
- `modal_app.py::pytorch_profile` and `modal_app.py::nsight_systems_profile` — detached T4 profiling runners
- `requirements-modal.txt` — GPU runtime dependencies
- `facefusion/execution.py` — execution providers and persistent TRT cache options
- `facefusion/profiler.py` — opt-in stage ranges and PyTorch Profiler export
- `facefusion/benchmarker.py` — captures the first measured cycle after warmup
- `modal_app.py` — T4-only detached profiling entry points and artifact Volume
- `tests/test_execution.py` — decimal-safe NVIDIA telemetry parser tests
- `facefusion/onnx_dynbatch.py` — lossless dynamic-batch ONNX rewriter (patches 43 `Reshape` shape constants and batch dim 0 in `hyperswap_1c_256.onnx`, `mean_abs_diff = 3.62e-07`)
- `facefusion/face_masker.py` — LRU-cached static read-only `float32` box mask
- `facefusion/face_helper.py` — `float32` `paste_back` alpha blending
- `facefusion/inference_manager.py` — thread-safe inference pool initialization lock
- `facefusion/processors/modules/face_swapper.py` — stat-cached source key, early single-face fast-path, cached source embedding, SIMD `blobFromImage` & `float32` crop prep/norm
- `docs/modal-benchmark-report.md` — detailed benchmark record and audit; T4 is
  the current comparison reference
- `docs/t4-tensorrt-profiling-analysis.md` — local trace analysis, hotspot
  ranking, and post-optimization profiler comparison
- `docs/t4-optimization-stop-report.md` — same-container A/B benchmark results
  across T4, L4, and A100-40GB (`cpu=1` and `cpu=2`), visual-quality metrics,
  Amdahl's Law GPU floor (`2.285 s` on T4), and formal stop decisions for
  T4 TensorRT host-only, native `tensorrt_runner.py`, and CUDA EP
