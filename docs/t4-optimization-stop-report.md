# T4, L4, and A100 Optimization Audit & Stop Report

## Blunt executive summary (same-container A/B correction)

An earlier comparison claimed `1.231×` on T4 (`3.00 s -> 2.44 s`) by comparing
a warm cache-reuse run (`2.44 s`) against the initial first-build T4 baseline
(`3.00 s`, recorded in the same process that spent 2,650 s building TensorRT
engines). **That `1.231×` T4 claim was a first-build vs cache-reuse comparison
artifact, not a real T4 speedup.**

To eliminate host/clock variance and cache-build artifacts, we ran controlled
**same-container A/B benchmarks** (`modal_app.py::ab_benchmark`) executing
unmodified upstream behavior (`FACEFUSION_HOST_OPT=0`) and our host
optimizations (`FACEFUSION_HOST_OPT=1`) back-to-back in fresh subprocesses on
the **exact same physical GPU container**, reusing the prebuilt `sm75`/`sm89`/`sm80`
TensorRT caches read-only across **T4, L4, and A100-40GB** at both `cpu=1` and
`cpu=2` (exact README 240p five-cycle warm TensorRT workload):

| GPU | CPU | Modal App ID | Baseline (`HOST_OPT=0`) | Optimized (`HOST_OPT=1`) | True Same-Container Speedup | Bottleneck Regime |
| --- | ---: | --- | --- | --- | ---: | --- |
| **T4** | 1 | `ap-b0vVX81xX2RPpCEJbmgEfn` | 2.43 s / 111.12 FPS | 2.42 s / 111.36 FPS | **1.002× (+0.2%)** | GPU-bound (`2.285 s` kernels) |
| **T4** | 2 | `ap-Wz7Eun2QGf5s94srQ6K49g` | 2.64 s / 102.36 FPS | 2.60 s / 103.75 FPS | **1.014× (+1.4%)** | GPU-bound (`2.285 s` kernels) |
| **L4** | 1 | `ap-rtVM9n03uTkHizTHSYwrco` | 1.69 s / 159.81 FPS | 1.65 s / 163.27 FPS | **1.022× (+2.2%)** | Mostly GPU-bound |
| **L4** | 2 | `ap-62cYfUxfdCkAc6ks1V7TdW` | 1.85 s / 145.79 FPS | 1.81 s / 149.52 FPS | **1.026× (+2.6%)** | Mostly GPU-bound |
| **A100-40GB** | 1 | `ap-FvjjnKVdYPcqiVdcDqYlPr` | 1.44 s / 187.48 FPS | **1.13 s / 238.78 FPS** | **1.274× (+27.4%)** | Host CPU-bound (unlocked!) |
| **A100-40GB** | 2 | `ap-sELtiCAY3rNeePeWToJkWW` | 1.42 s / 190.66 FPS | **1.10 s / 245.34 FPS** | **1.287× (+28.7%)** | Host CPU-bound (unlocked!) |

### Key takeaways

1. **On T4 (TensorRT), the true speedup of host optimizations is only `1.002×–1.014×`.**
   - Unmodified upstream `kan06avni/facefusion` on a warm cache-reuse T4 container already runs at `2.43–2.64 s` (`102–111 FPS`), already faster than the README's `2.88 s / 93.86 FPS`.
   - From Nsight SQLite (`t4_tensorrt.sqlite`), merged GPU kernel busy time on T4 is **`2.285 s`** (`70,740` kernels, `hyperswap_1c_256` FP16 static batch=1). Because host CPU work was already mostly overlapped behind the T4 GPU's `2.285 s` compute, cutting CPU `crop_preprocessing` by `-52.9%` only recovers `10–40 ms` of wall time on T4.
   - Reaching **1.1×–1.2× over the true warm T4 baseline (`2.43–2.64 s` → `<= 2.20 s`) is not feasible on T4** without changing model precision (INT8 quantization, risking visual quality) or rewriting the ONNX graph for dynamic batching (`B > 1`).
2. **On L4 (TensorRT), the true speedup is `1.022×–1.026×`** (still mostly GPU-bound).
3. **On A100-40GB (TensorRT), the exact same host optimizations deliver a verified `1.274×–1.287×` speedup** (`1.42 s → 1.10 s`, **`190.66 → 245.34 FPS`**), because the A100 GPU finishes `hyperswap_1c_256` fast enough that the host CPU overhead we removed was the true bottleneck.
4. **Why `cpu=1` looked faster than `cpu=2` across separate T4/L4 containers**: different Modal containers land on different physical nodes with ~8% host/GPU clock variance (`T4 cpu=1` baseline `2.43 s` vs `T4 cpu=2` baseline `2.64 s`). Comparing across different containers without same-container A/B control is unreliable.
5. **Visual quality** (`modal_app.py::visual_quality_check`, `ap-lGAa0CMOqfSkTbjn8L3ERf`, `ap-5BTxdaIJ9hEqgaAzB7UlZ4`):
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

## Stop decisions (rejected optimization lines)

### Stop Decision 1: T4 TensorRT 1.1×–1.2× target (above true warm cache-reuse baseline)
- **Evidence**: Same-container A/B on T4 shows unmodified baseline is already `2.43–2.64 s` (`102–111 FPS`) and optimized is `2.42–2.60 s` (`103.8–111.4 FPS`, `1.002×–1.014×`). Nsight SQLite confirms `2.285 s` merged GPU kernel busy time on T4 for `hyperswap_1c_256` FP16 static batch=1.
- **Reason for stopping**: Reaching `1.1×–1.2×` over the true warm T4 baseline (`<= 2.20 s`) is blocked by T4 FP16 GPU kernel compute (`2.285 s`), not host overhead. Only INT8 quantization (quality risk) or ONNX dynamic-batch graph rewriting could move that floor.

### Stop Decision 2: Custom native TensorRT 10 runner (`tensorrt_runner.py`) + CUDA Graph + cross-frame micro-batching (B=4, B=8)
- **Measured results**: `B=4` (`ap-1E5ZUtrHqGePGGwq7hOvZl`): **68.14 s / 3.96 FPS**; `B=8` (`ap-iWAhxMhdPK9My3Bi57Hgd3`): **38.55 s / 7.00 FPS**.
- **Reason for stopping**: `hyperswap_1c_256.onnx` has static batch=1, serializing CPU pre/post per micro-batch removed pipeline overlap, and default standalone builder tactics were 15–28× slower than ORT TRT EP's `trt_builder_optimization_level=5` engine. Reverted cleanly.

### Stop Decision 3: CUDA Execution Provider (`CUDAExecutionProvider`) 1.1× target on T4
- **Measured results**:
  - Host-opt (`ap-SK0OaxR1AMzx0UUXVoJUTd`, `ap-79o0nVhKMAnKk0HLrAosLR`, `ap-dqalMDOzNBMW00dZxShVoZ`): **5.48–5.57 s / 48.49–49.30 FPS** (~1.01×).
  - Micro-batching B=8 + CuPy IO binding (`ap-Lud2ZL5I3KgpddY0ozGmjw`): **6.80 s / 39.68 FPS** (regressed).
  - ONNX FP16 conversion (`ap-Or7TCxOZkzd42B6RpEfMN9`): **5.57 s / 48.50 FPS** (no speedup; 100% identical to FP32).
  - `prefer_nhwc: '1'` (`ap-oJNezOIUlzZt72tojB6UVh`): rejected by ORT 1.22 `CUDAExecutionProvider`.
- **Reason for stopping**: ORT `CUDAExecutionProvider` executes `hyperswap_1c_256.onnx` as hundreds of unfused per-op NCHW kernels (~20 ms/frame) without TensorRT Myelin graph fusion. Reverted all ineffective CUDA EP experiments.
