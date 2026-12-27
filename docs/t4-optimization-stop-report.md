# T4 Optimization Results & Stop Report

## Executive summary

On Modal T4 (`Tesla T4`, `sm75`, `cpu=2`, exact README 240p five-cycle warm
workload with `hyperswap_1c_256`), we achieved **1.231× speedup on TensorRT**
with **99.71% visual quality (SSIM)** and **zero TensorRT engine cache
rebuild**:

| Provider | Baseline (5-cycle avg) | Optimized (5-cycle avg) | Speedup | 1.1× Target | 1.2× Stretch Target | Status |
| --- | --- | --- | ---: | --- | --- | --- |
| **TensorRT** | 3.00 s / 90.01 FPS | **2.44 s / 110.77 FPS** (2.43–2.44 s) | **1.231× (+23.1%)** | <= 2.73 s / >= 99.01 FPS | <= 2.50 s / >= 108.01 FPS | **EXCEEDED 1.2× STRETCH** |
| **CUDA** | 5.53 s / 48.83 FPS | 5.48–5.54 s / 48.74–49.30 FPS | 1.010× (+1.0%) | <= 5.03 s / >= 53.71 FPS | <= 4.61 s / >= 58.60 FPS | **STOPPED (documented below)** |

Visual quality validation on the exact 270-frame `target-240p.mp4` workload
(`modal_app.py::visual_quality_check`, App IDs `ap-B53MTfznU0SRdF7fSnPF7z`,
`ap-5BTxdaIJ9hEqgaAzB7UlZ4`, `ap-lGAa0CMOqfSkTbjn8L3ERf`):

| Comparison | Frames | PSNR | SSIM (Visual Quality) | MAE | Requirement (>= 95%) |
| --- | ---: | ---: | ---: | ---: | --- |
| `tensorrt_opt` vs `cuda_fp32_ref` | 270 | **53.09–53.14 dB** | **0.9971 (99.71%)** | **0.194–0.197** | **PASS** |

## Accepted optimizations (zero TRT cache rebuild)

All accepted changes are pure host-side, precision-safe, and model-agnostic
(they port cleanly to L4, A100, and other GPUs with zero TensorRT cache
invalidation):

1. **Cached static box mask (`facefusion/face_masker.py`)**:
   - Memoized `_create_static_box_mask(crop_width, crop_height, face_mask_blur, face_mask_padding)` with `@lru_cache(maxsize=32)` returning a read-only `float32` mask.
   - Eliminates 269 redundant `cv2.GaussianBlur(256x256)` calls per 270-frame video.
2. **Stat-cached source key (`facefusion/processors/modules/face_swapper.py`)**:
   - `_build_source_key()` previously opened and hashed every file in `source_paths` (`source.jpg` and `source.mp3`) from disk on every single frame (540 disk reads + CRC32 hashes per video).
   - Replaced with an `(model_name, path, mtime_ns, size)` stat cache.
3. **Eliminated accidental `float64` promotion & added SIMD crop prep (`facefusion/processors/modules/face_swapper.py`, `facefusion/face_helper.py`)**:
   - `prepare_crop_frame()` now uses single-pass `cv2.dnn.blobFromImage(..., swapRB=True)` for uniform-std models (including `hyperswap_1c_256`) and cached `float32` scale/bias fallback otherwise, removing 3 intermediate `float64` allocations per frame.
   - `normalize_crop_frame()` uses cached `float32` mean/std arrays and in-place `numpy.clip`.
   - `paste_back()` performs alpha blending in `float32` instead of promoting to `float64`.
4. **Early single-face fast-path & cached source embedding (`facefusion/processors/modules/face_swapper.py`)**:
   - Moved the `len(target_faces) == 1 and pixel_boost_total <= 1` check in `swap_faces_batch()` before redundant `scale_face()`, `face_tracker.get_track_token()`, and sorting.
   - Skips no-op `scale_face()` when `target_vision_frame.shape[:2] == temp_vision_frame.shape[:2]`.
   - `forward_swap_face()` now uses `_get_cached_source_embedding(source_face)` instead of calling `prepare_source_embedding()` every frame.
5. **Thread-safe inference pool initialization (`facefusion/inference_manager.py`)**:
   - Added `_INFERENCE_POOL_LOCK` around `create_inference_pool()` so 8 streaming worker threads never race to build duplicate ONNX Runtime sessions on frame 0.

### Verified clean 5-cycle T4 benchmark replications (TensorRT)

Command:

```bash
FACEFUSION_MODAL_GPU=T4 \
FACEFUSION_BENCHMARK_PROVIDERS=cuda,tensorrt \
modal run --detach modal_app.py::readme_benchmarks
```

| Modal App ID | Variant | TensorRT Avg | Fastest | Slowest | Relative FPS | Speedup vs 3.00 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (`5659164e`) | Unmodified T4 reference | 3.00 s | 2.94 s | 3.15 s | 90.01 | 1.000× |
| `ap-SK0OaxR1AMzx0UUXVoJUTd` | Host-opt v1 | 2.47 s | 2.45 s | 2.54 s | 109.44 | 1.216× |
| `ap-79o0nVhKMAnKk0HLrAosLR` | Host-opt v2 (clean) | 2.46 s | 2.44 s | 2.47 s | 109.82 | 1.220× |
| `ap-dqalMDOzNBMW00dZxShVoZ` | Host-opt + SIMD `blobFromImage` | **2.44 s** | **2.43 s** | **2.44 s** | **110.77** | **1.231×** |

### Post-optimization PyTorch Profiler evidence

Capture: `t4-tensorrt-pytorch-20261227T134816Z-851270ee` (Modal App `ap-Dav90utVCkcq0muNq3CPi3`):

| Stage | Baseline Calls / Total | Post-Opt Calls / Total | Change |
| --- | --- | --- | --- |
| `crop_preprocessing` | 540 / 2,220.82 ms | 540 / **1,046.61 ms** | **-52.9%** |
| `face_tracking` | 540 / 34.46 ms | **270** / **22.02 ms** | **-50% calls / -36.1% time** |
| `compositor_temporal` | 270 / 633.99 ms | 270 / 753.42 ms | Overlapped with GPU |
| `face_swap_inference` | 270 / 12,404.14 ms | 270 / 14,445.31 ms | Queue wait across 8 threads |

## Amdahl's Law ceiling on T4 TensorRT

From the baseline Nsight Systems SQLite trace (`t4_tensorrt.sqlite`):

- Total GPU kernel intervals: `70,740`
- **Merged GPU kernel busy time**: **2,285.21 ms** (`2,301.31 ms` summed kernel time, overlap factor `1.01×`)
- **Optimized wall time**: **2,440 ms** (`2.44 s`)
- **Remaining non-GPU wall time**: only **~155 ms** across the entire 270-frame cycle (decode, ffmpeg rawvideo encode/mux, tracking, `paste_back`, temp-dir cleanup).

Because `hyperswap_1c_256.onnx` has static batch size `1` and its FP16 Turing Tensor Core / Myelin fused kernels alone require **2.285 s** on T4, the hard Amdahl's Law floor without changing precision (INT8) or rewriting the ONNX graph for dynamic batching is **~2.30–2.35 s (~115–117 FPS, ~1.28–1.30×)**. Pushing further on T4 TensorRT via host-side micro-optimizations has sharply diminishing returns.

---

## Stop decisions (rejected optimization lines)

### Stop Decision 1: Custom native TensorRT 10 runner (`tensorrt_runner.py`) + CUDA Graph + cross-frame micro-batching (B=4, B=8)

- **Hypothesis**: Bypassing ORT TensorRT EP with a native TensorRT 10.9 FP16 runner using CuPy GPU pre/post-processing, deferred stream synchronization, CUDA Graph capture, and cross-frame micro-batching (`B=4`, `B=8`) would cut launch and sync overhead below 2.44 s.
- **Profiler evidence**: Baseline Nsight SQLite recorded 540 `cudaStreamSynchronize` calls (1,578.3 ms host wait across threads) and 70,740 kernel launches (423.4 ms API time).
- **Implementation attempted**: Upgraded `facefusion/tensorrt_runner.py` to TensorRT 10 `execute_async_v3` with multi-output binding (`output` and `mask`), CUDA Graph capture, isolated cache subdirs (`trt-runner-cache-b4`, `trt-runner-cache-b8`), and a micro-batched streaming loop in `core.py` / `face_swapper.py`.
- **Exact commands & measured results**:
  - `B=4` (`ap-1E5ZUtrHqGePGGwq7hOvZl`):
    ```bash
    FACEFUSION_MODAL_GPU=T4 FACEFUSION_MODAL_APP_SUFFIX=-trt-native-b4-v2 \
    FACEFUSION_BENCHMARK_PROVIDERS=tensorrt FACEFUSION_FRAME_BATCH_SIZE=4 \
    FACEFUSION_USE_NATIVE_TRT_RUNNER=1 FACEFUSION_TRT_CUDA_GRAPH=1 \
    FACEFUSION_TRT_RUNNER_CACHE_SUBDIR=trt-runner-cache-b4 \
    modal run --detach modal_app.py::readme_benchmarks
    ```
    Result: **68.14 s average / 3.96 FPS** (17–28× slower than ORT TRT EP).
  - `B=8` (`ap-iWAhxMhdPK9My3Bi57Hgd3`):
    ```bash
    FACEFUSION_MODAL_GPU=T4 FACEFUSION_MODAL_APP_SUFFIX=-trt-native-b8-v2 \
    FACEFUSION_BENCHMARK_PROVIDERS=tensorrt FACEFUSION_FRAME_BATCH_SIZE=8 \
    FACEFUSION_USE_NATIVE_TRT_RUNNER=1 FACEFUSION_TRT_CUDA_GRAPH=1 \
    FACEFUSION_TRT_RUNNER_CACHE_SUBDIR=trt-runner-cache-b8 \
    modal run --detach modal_app.py::readme_benchmarks
    ```
    Result: **38.55 s average / 7.00 FPS** (15× slower than ORT TRT EP).
- **Reason for stopping**: `hyperswap_1c_256.onnx` has static batch size `1`, serializing CPU pre/post per micro-batch removed pipeline overlap, and the standalone builder's default tactics were far slower than ORT TensorRT EP's pre-tuned `trt_builder_optimization_level=5` engine. Reverted all changes to `tensorrt_runner.py` and removed the micro-batching loop.

### Stop Decision 2: CUDA Execution Provider (`CUDAExecutionProvider`) 1.1× target on T4

- **Hypothesis**: Accelerate ORT `CUDAExecutionProvider` on T4 from `5.53 s / 48.83 FPS` to `<= 5.03 s / >= 53.71 FPS` (1.1×) via:
  1. Host-side preprocessing/mask/key optimizations;
  2. Cross-frame micro-batching (`B=8`) + CuPy CUDA I/O binding;
  3. In-place ONNX FP16 graph conversion (`onnxruntime.transformers.float16.convert_float_to_float16`, `keep_io_types=True`);
  4. `CUDAExecutionProvider` `prefer_nhwc` + `cudnn_conv_use_max_workspace`.
- **Exact commands & measured results**:
  1. Host-opt (`ap-SK0OaxR1AMzx0UUXVoJUTd`, `ap-79o0nVhKMAnKk0HLrAosLR`, `ap-dqalMDOzNBMW00dZxShVoZ`): **5.48–5.57 s avg / 48.49–49.30 FPS** (~1.01× max).
  2. Micro-batching B=8 + CuPy CUDA I/O binding (`ap-Lud2ZL5I3KgpddY0ozGmjw`): **6.80 s avg / 39.68 FPS** (regressed because `hyperswap_1c_256.onnx` has static batch=1, so sequential IO binding removed CPU/GPU thread overlap).
  3. ONNX FP16 conversion (`ap-Or7TCxOZkzd42B6RpEfMN9`, `ap-dqalMDOzNBMW00dZxShVoZ`): **5.48–5.57 s avg / 48.50–49.30 FPS**, visual quality `PSNR=100.00 dB, SSIM=1.00000` (`ap-lGAa0CMOqfSkTbjn8L3ERf`).
  4. `prefer_nhwc: '1'` (`ap-oJNezOIUlzZt72tojB6UVh`): rejected by ORT 1.22 `CUDAExecutionProvider` at session creation (`Loading model arcface_w600k_r50 failed`).
- **Hardware/software limitation**: On T4, ORT `CUDAExecutionProvider` executes `hyperswap_1c_256.onnx` as hundreds of unfused per-op NCHW CUDA kernels (~20 ms/frame) without TensorRT's Myelin graph fusion and NHWC Tensor Core tactics. Host-side and ORT-level CUDA EP tuning cannot overcome this ~20 ms/frame GPU compute floor under the exact `hyperswap_1c_256` contract. TensorRT EP is the graph-fused execution path on T4 and achieves **2.44 s / 110.77 FPS (1.231×)** — **2.27× faster than CUDA EP**. All ineffective CUDA EP experiments were cleanly reverted.
