# T4, L4, and A100 Optimization Audit & Stop Report

## Measurement protocol (anti-inflation standard)

All speedup claims in this project compare **baseline = `kan06avni/facefusion`
(`5659164e`)** (not stock FaceFusion 3.5.1 and not undocumented README numbers)
against **optimized = our fork's branch (`t4-tensorrt-opt`)** using
**alternating multi-trial same-container A/B** (`modal_app.py::ab_repeated_benchmark`:
alternating `B→O` and `O→B` pairs in fresh subprocesses on the exact same
physical GPU container, reusing prebuilt `sm75`/`sm89`/`sm80` TensorRT caches
read-only).

Why this protocol is mandatory:
- Comparing a warm cache-reuse T4 run (`2.44 s`) against the initial first-build
  T4 run (`3.00 s`) created a false `1.231×` T4 artifact.
- Comparing separate A100 containers (`ap-sucbGHh5MDkPmSkbefHqcu` vs
  `ap-11OCu9y9TuyEbx0NhAsLP0`) inflated A100 TensorRT to `1.456×` due to
  baseline host jitter (`1.36–1.79 s`).
- Running a single non-alternating `B→O` pair on a fresh A100 container
  (`ap-sELtiCAY3rNeePeWToJkWW`) inflated A100 TensorRT to `1.287×` due to
  first-run OS page-cache effects.

---

## Verified 10-trial alternating A/B results on A100-40GB (`cpu=2`)

Two independent A100-40GB containers (`ap-dj3FGAbYrl1AnI74qOdkFE` and
`ap-gK6bGVLhznxB0aq9apaBka`) each ran **5 alternating 5-cycle A/B pairs**
(**10 paired trials = 50 baseline cycles + 50 optimized cycles** per provider):

| Provider | Baseline (`HOST_OPT=0`) Mean ± SD (Median) | Optimized (`HOST_OPT=1`) Mean ± SD (Median) | True Paired Speedup Mean (Median) | Min–Max | Win Rate |
| --- | --- | --- | ---: | --- | ---: |
| **CUDA** | 1.585 ± 0.048 s (1.575 s) / **170.46 ± 5.08 FPS** | **1.453 ± 0.049 s** (1.445 s) / **185.88 ± 6.05 FPS** | **1.091× (1.094×)** | 1.017×–1.169× | **10 / 10** |
| **TensorRT** | 1.222 ± 0.052 s (1.220 s) / **221.38 ± 9.65 FPS** | **1.093 ± 0.009 s** (1.090 s) / **247.02 ± 2.04 FPS** | **1.118× (1.118×)** | 1.055×–1.195× | **10 / 10** |

Container-to-container agreement on A100 TensorRT was within **0.05%**
(`1.1175×` on Container 1 vs `1.1180×` on Container 2), and optimized TensorRT
reduced latency standard deviation by **5.8×** (`0.052 s → 0.009 s`).

## Verified same-container A/B results on T4 and L4 (TensorRT, 240p, 5 warm cycles)

| GPU | CPU | Modal App ID | Baseline (`HOST_OPT=0`) | Optimized (`HOST_OPT=1`) | True Same-Container Speedup | Bottleneck Regime |
| --- | ---: | --- | --- | --- | ---: | --- |
| **T4** | 1 | `ap-b0vVX81xX2RPpCEJbmgEfn` | 2.43 s / 111.12 FPS | 2.42 s / 111.36 FPS | **1.002× (+0.2%)** | GPU-bound (`2.285 s` kernels) |
| **T4** | 2 | `ap-Wz7Eun2QGf5s94srQ6K49g` | 2.64 s / 102.36 FPS | 2.60 s / 103.75 FPS | **1.014× (+1.4%)** | GPU-bound (`2.285 s` kernels) |
| **L4** | 1 | `ap-rtVM9n03uTkHizTHSYwrco` | 1.69 s / 159.81 FPS | 1.65 s / 163.27 FPS | **1.022× (+2.2%)** | Mostly GPU-bound |
| **L4** | 2 | `ap-62cYfUxfdCkAc6ks1V7TdW` | 1.85 s / 145.79 FPS | 1.81 s / 149.52 FPS | **1.026× (+2.6%)** | Mostly GPU-bound |

Visual quality (`modal_app.py::visual_quality_check`, `ap-lGAa0CMOqfSkTbjn8L3ERf`,
`ap-5BTxdaIJ9hEqgaAzB7UlZ4`):
- `tensorrt_opt` vs `cuda_fp32_ref` across all 270 frames: **53.09–53.14 dB PSNR, 0.9971 SSIM (99.71%), 0.194–0.197 MAE**. Zero pipeline stages were removed or weakened.

## Accepted host optimizations (zero TRT cache rebuild)

1. **Cached static box mask (`facefusion/face_masker.py`)**: `@lru_cache(maxsize=32)` read-only `float32` box mask; eliminates 269 redundant `cv2.GaussianBlur(256x256)` calls per video.
2. **Stat-cached source key (`facefusion/processors/modules/face_swapper.py`)**: caches `_build_source_key()` by `(model_name, path, mtime_ns, size)`; eliminates 540 disk reads + CRC32 hashes per video.
3. **`float32` + SIMD `cv2.dnn.blobFromImage` crop prep and `float32` normalization/blending (`face_swapper.py`, `face_helper.py`)**: eliminates accidental `float64` promotion and intermediate allocations.
4. **Early single-face fast-path & cached source embedding (`face_swapper.py`)**: dispatches single-face / pixel-boost-1 frames before redundant scaling/tracking/sorting, cutting `face_tracking` calls from `540 → 270`, and reuses `_get_cached_source_embedding()`.
5. **Thread-safe inference pool initialization (`facefusion/inference_manager.py`)**: `_INFERENCE_POOL_LOCK` prevents multi-threaded duplicate session creation on frame 0.

Post-optimization PyTorch Profiler (`t4-tensorrt-pytorch-20261227T134816Z-851270ee`, App `ap-Dav90utVCkcq0muNq3CPi3`):
- `crop_preprocessing`: **2,220.82 ms → 1,046.61 ms (-52.9%)**
- `face_tracking`: **540 calls (34.46 ms) → 270 calls (22.02 ms) (-50% calls, -36.1% time)**

---

## Only realistic path for further lossless speedup on T4 and L4

Without using INT8 quantization or anything that degrades visual quality:

> **Rewrite `hyperswap_1c_256.onnx` for dynamic batch (`B=4/8`) + rebuild an
> opt-level-5 TensorRT FP16 engine + pipelined cross-frame batching** (a true
> 3-stage overlapped pipeline: CPU decode/detect/warp batch `k+1` ‖ GPU TRT
> batch `k` ‖ CPU paste/encode batch `k-1`).

Expected lossless ceiling from this path:
- **T4**: ~**1.15–1.25×** (~50% of T4 GPU time is large convs that already saturate 40 SMs at `B=1`; ~50% is small memory-bound kernels/launches that benefit from batching).
- **L4**: ~**1.15–1.35×** (L4 has 121 TFLOPS FP16 on 300 GB/s memory bandwidth, so it is more memory-bandwidth-starved at `B=1` than T4).

---

## Stop decisions (rejected optimization lines)

### Stop Decision 1: Host-only optimizations for T4 / L4 TensorRT 1.1×–1.2× target
- **Evidence**: Same-container A/B shows T4 is `1.002×–1.014×` (`2.43–2.64 s` baseline vs `2.285 s` merged GPU kernel floor in Nsight SQLite) and L4 is `1.022×–1.026×`.
- **Reason for stopping**: Both T4 and L4 are ~90% GPU-kernel-bound at FP16 static batch=1; host-only work cannot reach 1.1× on either GPU.

### Stop Decision 2: Custom native TensorRT 10 runner (`tensorrt_runner.py`) + CUDA Graph + synchronous micro-batching (B=4, B=8)
- **Measured results**: `B=4` (`ap-1E5ZUtrHqGePGGwq7hOvZl`): **68.14 s / 3.96 FPS**; `B=8` (`ap-iWAhxMhdPK9My3Bi57Hgd3`): **38.55 s / 7.00 FPS**.
- **Reason for stopping**: `hyperswap_1c_256.onnx` has static batch=1, serializing CPU pre/post per micro-batch removed pipeline overlap, and default standalone builder tactics were 15–28× slower than ORT TRT EP's `trt_builder_optimization_level=5` engine. Reverted cleanly.

### Stop Decision 3: CUDA Execution Provider (`CUDAExecutionProvider`) 1.1× target on T4
- **Measured results**:
  - Host-opt (`ap-SK0OaxR1AMzx0UUXVoJUTd`, `ap-79o0nVhKMAnKk0HLrAosLR`, `ap-dqalMDOzNBMW00dZxShVoZ`): **5.48–5.57 s / 48.49–49.30 FPS** (~1.01×).
  - Micro-batching B=8 + CuPy IO binding (`ap-Lud2ZL5I3KgpddY0ozGmjw`): **6.80 s / 39.68 FPS** (regressed).
  - ONNX FP16 conversion (`ap-Or7TCxOZkzd42B6RpEfMN9`): **5.57 s / 48.50 FPS** (no speedup; 100% identical to FP32).
  - `prefer_nhwc: '1'` (`ap-oJNezOIUlzZt72tojB6UVh`): rejected by ORT 1.22 `CUDAExecutionProvider`.
- **Reason for stopping**: ORT `CUDAExecutionProvider` executes `hyperswap_1c_256.onnx` as hundreds of unfused per-op NCHW kernels (~20 ms/frame) without TensorRT Myelin graph fusion. Reverted all ineffective CUDA EP experiments.
