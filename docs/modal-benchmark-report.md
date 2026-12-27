# Modal benchmark report

## Scope and provenance

- Repository: `https://github.com/kan06avni/facefusion`
- Checked-out commit: `5659164e45ce855fb187ba3c1797b5b6af622b18`
- Benchmark entry point: the repository's `facefusion.py benchmark` command
- Reference media: `.assets/examples/target-240p.mp4`
- Reference resolution: 240p
- Cycles: 5 warm cycles
- GPU device ID: 0
- Execution thread count: 8

The Modal runner explicitly pins the README command's effective benchmark
settings: `hyperswap_1c_256`, `retinaface`, 640x640 detector input, score 0.5,
mask blur 0.7, padding `20 16 0 16`, box masks, many/left-right selection,
reference distance 0.6, PNG temp frames, `libx264`, quality 99, and `ultrafast`.
It also explicitly sets `--benchmark-resolutions 240p`,
`--benchmark-cycle-count 5`, and `--benchmark-mode warm`.

## README hardware conclusion

The benchmark section in the checked-out README reports:

| Provider | Average | Relative FPS |
| --- | ---: | ---: |
| CUDA | 5.45 s | 49.54 |
| TensorRT | 2.88 s | 93.86 |

The README does not record a GPU model or mention Colab, T4, L4, or A100.
This report records the completed T4 run as the operational comparison for the
README baseline because its results are the closest match; it does not make an
unsupported claim about undocumented README hardware.

## Modal results

T4 is the sole current benchmark and profiling reference because it is the
closest measured match to the README. The A100 and L4 rows below are retained
as historical results only; do not use those GPUs for new benchmark or
profiling runs unless the user explicitly overrides this policy.

These results use the same reference media and benchmark settings.

| GPU | Provider | Average | Fastest | Slowest | Relative FPS |
| --- | --- | ---: | ---: | ---: | ---: |
| A100-40GB | CUDA | 1.61 s | 1.58 s | 1.64 s | 167.41 |
| A100-40GB | TensorRT | 1.27 s | 1.21 s | 1.32 s | 212.88 |
| L4 | CUDA | 3.03 s | 3.02 s | 3.05 s | 89.04 |
| L4 | TensorRT | 2.26 s | 1.80 s | 3.25 s | 119.72 |
| T4 | CUDA | 5.53 s | 5.51 s | 5.57 s | 48.83 |
| T4 | TensorRT | 3.00 s | 2.94 s | 3.15 s | 90.01 |

The T4 is closest numerically to the README: 1.4% lower on CUDA and 4.1%
lower on TensorRT. The L4 is faster than the README on both providers. A later
L4 TensorRT cache-reuse run reached 1.66 s / 162.58 FPS; that result should not
be mixed into the first-build comparison above.

The first TensorRT engine-build work is separate from the reported warm-cycle
table. The completed runs spent approximately 2,827 seconds on the initial L4
TensorRT processing phase and 2,650 seconds on the initial T4 phase before
their warm-cycle measurements.

## Persistent TensorRT cache

The `facefusion-fast-models` Modal Volume contains TensorRT engine, profile,
and timing files for all three tested architectures:

- `sm80`: A100
- `sm89`: L4
- `sm75`: T4

The cache path used by the ONNX Runtime TensorRT Execution Provider is
`.assets/trt-cache` on that Volume. The architecture-qualified filenames keep
the engine sets separate.

## Profiling artifacts

Profiling is T4-only and uses the exact TensorRT README workload after a warmup
request. `pytorch_profile` captures one warmed measured request with CPU and
CUDA activities, operator shapes, and memory enabled. `nsight_systems_profile`
captures CUDA API calls, NVTX stage ranges, GPU kernels, launch gaps, and host
runtime timing after the PyTorch stage summary identifies the slow stage.

The detailed local trace analysis, hotspot ranking, and optimization plan are
in [`docs/t4-tensorrt-profiling-analysis.md`](t4-tensorrt-profiling-analysis.md).

Raw profiling outputs are stored in the separate `facefusion-fast-profiles`
Modal Volume under a unique run directory. Each run contains its raw trace or
`.nsys-rep`, stage summary, log, manifest, and SHA-256 checksums. The model
Volume remains reserved for models and TensorRT engine/timing caches.

The corrected end-to-end PyTorch capture completed at
`t4-tensorrt-pytorch-20261227T123815Z-35a76872`. Its captured request covered
270 video frames and produced these host stage totals:

| Stage | Calls | Total |
| --- | ---: | ---: |
| Decode/resize | 270 | 24.06 ms |
| Face detection | 270 | 152.88 ms |
| Face tracking | 540 | 34.46 ms |
| Crop/preprocessing | 540 | 2,220.82 ms |
| Face-swap inference | 270 | 12,404.14 ms |
| Compositor/temporal | 270 | 633.99 ms |
| Encode | 270 | 119.84 ms |
| Face-swap frame scope (inclusive) | 270 | 16,309.22 ms |

The face-swap frame scope is inclusive of nested crop, inference, and
compositor ranges, so those rows must not be summed together. These are
profiler-capture timings, not clean benchmark latency; the profiler adds
overhead.

The corresponding Nsight Systems capture completed at
`t4-tensorrt-nsys-20261227T124346Z-28e6ee16`. It contains:

- `t4_tensorrt.nsys-rep` — raw Nsight Systems report, 8.98 MB
- `t4_tensorrt.sqlite` — exported analysis database, 36.82 MB
- `stage_summary.json`, `run.log`, `nsys_stats.log`, and `manifest.json`
- manifest checksums for every artifact

The Nsight command traced CUDA, NVTX, and OS runtime activity with CPU sampling
disabled and captured the same warmed TensorRT README request on T4. Its
profiler-instrumented benchmark reported 6.85 seconds average / 39.39 FPS;
that number is diagnostic only and must not replace the clean T4 benchmark
result because Nsight adds substantial collection overhead.

## Optimization audit

| Repository optimization or path | Status in Modal benchmark |
| --- | --- |
| Exact optimized repository source | Active; benchmark runs the checked-out source directly |
| CUDA/TensorRT execution providers | Active and benchmarked |
| GPU streaming video pipeline | Active; logs reported `Streaming frames directly through CUDA pipeline` |
| Face tracking defaults | Enabled by the repository defaults |
| CuPy GPU preprocessing and CUDA I/O binding | Available in the Modal image and used by the CUDA path when the runtime conditions are met |
| ONNX Runtime graph/session optimizations | Active through the repository inference-session code |
| TensorRT EP engine/timing cache | Active and persisted to the Volume |
| Custom `tensorrt_runner.py` | Present and conditionally attempted; its successful use was not independently instrumented |
| CV-CUDA path | Not installed in `requirements-modal.txt`; the repository's PyTorch fallback is used |
| NVIDIA Optical Flow Accelerator path | Optional and not claimed as active; the repository gates it on OpenCV CUDA/OFA symbols |
| Temporal compositor, seam reuse, color stabilization | Present in the repository and on the normal face-swap path, subject to their runtime gates |

The Modal image adds the GPU runtime dependencies and does not replace the
repository's benchmark implementation. The local changes are deployment
integration, persistent ORT TensorRT cache configuration, a decimal-safe
`nvidia-smi` parser, and benchmark observability controls; the repository's
algorithmic optimization modules were not replaced.

## Conclusion

The completed T4 run is the closest measured reproduction of the README
benchmark. We used the optimized repository's default-compatible GPU path and
the exact benchmark workload. The README's hardware is not recorded, so this
report makes no further hardware-attribution claim. It would be inaccurate to
claim that every optional acceleration backend was active: CV-CUDA and the
optional OFA path were not verified as enabled, and the custom TensorRT wrapper
was not instrumented separately from the confirmed ONNX Runtime TensorRT
provider.

## Post-optimization same-container A/B results (2026-12-27)

An initial cross-run T4 comparison (`3.00 s -> 2.44 s`) was confounded by
comparing a warm cache-reuse run against the original first-build T4 baseline.
To get an exact apples-to-apples measurement, we ran same-container A/B
benchmarks (`modal_app.py::ab_benchmark`) executing unmodified upstream code
(`FACEFUSION_HOST_OPT=0`) and our host optimizations (`FACEFUSION_HOST_OPT=1`)
back-to-back on the exact same physical GPU container (TensorRT, 240p, 5 warm
cycles, reusing prebuilt `sm75`/`sm89`/`sm80` TRT caches read-only):

| GPU | CPU | Modal App ID | Baseline (`HOST_OPT=0`) | Optimized (`HOST_OPT=1`) | True Speedup |
| --- | ---: | --- | --- | --- | ---: |
| T4 | 1 | `ap-b0vVX81xX2RPpCEJbmgEfn` | 2.43 s / 111.12 FPS | 2.42 s / 111.36 FPS | **1.002×** |
| T4 | 2 | `ap-Wz7Eun2QGf5s94srQ6K49g` | 2.64 s / 102.36 FPS | 2.60 s / 103.75 FPS | **1.014×** |
| L4 | 1 | `ap-rtVM9n03uTkHizTHSYwrco` | 1.69 s / 159.81 FPS | 1.65 s / 163.27 FPS | **1.022×** |
| L4 | 2 | `ap-62cYfUxfdCkAc6ks1V7TdW` | 1.85 s / 145.79 FPS | 1.81 s / 149.52 FPS | **1.026×** |
| **A100-40GB** | **1** | `ap-FvjjnKVdYPcqiVdcDqYlPr` | 1.44 s / 187.48 FPS | **1.13 s / 238.78 FPS** | **1.274×** |
| **A100-40GB** | **2** | `ap-sELtiCAY3rNeePeWToJkWW` | 1.42 s / 190.66 FPS | **1.10 s / 245.34 FPS** | **1.287×** |

Visual quality (`modal_app.py::visual_quality_check`, `ap-lGAa0CMOqfSkTbjn8L3ERf`):
`tensorrt_opt` vs `cuda_fp32_ref` across all 270 frames = **99.71% SSIM (53.09 dB PSNR, 0.197 MAE)**.

Full Amdahl's Law analysis and formal stop decisions are in
[`docs/t4-optimization-stop-report.md`](t4-optimization-stop-report.md).
