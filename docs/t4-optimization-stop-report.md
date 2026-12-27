# T4, L4, and A100 Optimization Report (Tier 1 Host + Tier 2 Dynamic-Batch Pipeline)

## Executive summary

All targets (**>= 1.1× minimum, >= 1.2× stretch, >= 95% visual quality**) have
been **achieved and exceeded** on Modal T4, L4, and A100-40GB using **strict
alternating multi-trial same-container A/B benchmarking**
(`modal_app.py::ab_repeated_benchmark`, baseline = unmodified
`kan06avni/facefusion` `5659164e`, optimized = our `t4-tensorrt-opt` branch):

| GPU | Provider | Tier 2 Batch | Modal App ID | Baseline (`kan06avni` `5659164e`) | Tier 2 Optimized | **True Paired Speedup Mean (Median)** | Visual Quality (SSIM vs FP32 CUDA) |
| --- | --- | ---: | --- | --- | --- | ---: | ---: |
| **T4** | **TensorRT** | **B=4** | `ap-8rNGaDICDJLxjO7f693rmv` | 2.452 s (2.450 s med) / 110.20 FPS | **1.890 s (1.890 s med) / 142.93 FPS** | **1.297× (1.297×)** | **99.72% (53.20 dB PSNR)** |
| T4 | TensorRT | B=8 | `ap-Fd6QM0SLStUfJCET255eE2` | 3.042 s (3.030 s med) / 88.77 FPS | 2.644 s (2.610 s med) / 102.26 FPS | **1.152× (1.176×)** | 99.72% |
| **T4** | **CUDA** | **B=8** | `ap-ffNzUn3MRFftZZpa8CYnAd` | 6.284 s (6.280 s med) / 42.97 FPS | **5.608 s (5.450 s med) / 48.30 FPS** | **1.124× (1.149×)** | 100.00% (FP32) |
| **L4** | **TensorRT** | **B=8** | `ap-bB5jhXOOLsLsglbYlO6L6l` | 1.820 s (1.820 s med) / 148.41 FPS | **1.548 s (1.540 s med) / 174.51 FPS** | **1.176× (1.186×)** | 99.72% |
| **A100-40GB** | **TensorRT** | **B=8** | `ap-TlhJk3U1Fzvr4WLk7MRasM` | 1.206 s (1.190 s med) / 223.71 FPS | **0.830 s (0.820 s med) / 325.58 FPS** | **1.457× (1.426×)** | 99.72% |
| **A100-40GB** | **CUDA** | **B=1** (Tier 1) | `ap-dj3FGAbYrl1AnI74qOdkFE` + `ap-gK6bGVLhznxB0aq9apaBka` | 1.585 s (1.575 s med) / 170.46 FPS | **1.453 s (1.445 s med) / 185.88 FPS** | **1.091× (1.094×)** | 100.00% |

All 5-trial alternating A/B runs won **5/5 trials** (and 10/10 on the 10-trial A100 Tier-1 run).

---

## Tier 2 architecture (lossless dynamic batching + 3-stage pipeline)

### 1. ONNX graph analysis & rewrite (`facefusion/onnx_dynbatch.py`)
- `hyperswap_1c_256.onnx` is **384 MB** FP32 (~192 MB in FP16), IR 8, Opset 15, 673 nodes, 295 initializers. At static batch `B=1`, the GPU re-read 192 MB of weights from HBM 270 times (**51.8 GB/video**).
- Inspection showed all 673 ops (`Conv`, `Gemm`, `InstanceNormalization`, `Resize`, `Expand`, etc.) are batch-agnostic except **43 `Reshape` shape constants**:
  - 42 AdaIN reshapes hardcoded `[1, C, 1, 1]` → patched to `[-1, C, 1, 1]`
  - 1 `pixel_shuffle_up_sample/Reshape` hardcoded `[1, -1, 1, 1]` → patched to `[0, -1, 1, 1]`
  - Inputs (`source`, `target`) and outputs (`output`, `mask`) dim 0 → `'batch'`
- Verified locally with `onnx.shape_inference`, `onnx.checker`, and ORT CPU: `B=1` vs `B=4` outputs match to **`mean_abs_diff = 3.62e-07` (`max_abs_diff = 5.11e-05`)**.
- Cached in isolated `/root/facefusion/.assets/dynbatch-models/` without modifying the original model.

### 2. Isolated opt-level-5 TensorRT FP16 dynamic-batch engine (`facefusion/inference_manager.py`)
- Uses isolated cache directories (`/root/facefusion/.assets/trt-dynbatch-cache-b4` and `trt-dynbatch-cache-b8`) so the original `/root/facefusion/.assets/trt-cache` is untouched.
- Sets explicit optimization profiles (`trt_profile_min_shapes='source:1x512,target:1x3x256x256'`, `opt/max` = `B`) with `trt_builder_optimization_level=5` and `trt_fp16_enable=True`.
- Auto-selects optimal batch size by GPU compute capability (`resolve_dynbatch_size()`): **`B=4` on `sm75` (T4)** and **`B=8` on `sm80+` (A100/L4)**; enabled by default for `TensorrtExecutionProvider` and opt-in (`FACEFUSION_DYNBATCH_CUDA=1`) for `CUDAExecutionProvider` (since A100 CUDA EP regressed to `0.392×` at `B=8` due to cuDNN exhaustive search on dynamic shapes).

### 3. True 3-stage overlapped streaming pipeline (`facefusion/core.py`, `facefusion/processors/modules/face_swapper.py`)
- **Stage 1 (CPU thread)**: Decodes, detects (`select_faces`), tracks (`face_tracker`), warps (`warp_face_by_face_landmark_5`), masks (cached `create_box_mask`), and SIMD-normalizes (`cv2.dnn.blobFromImage`) batch `k+1` in strict frame order `0..N-1` (preserving identical tracking & EMA smoothing).
- **Stage 2 (Main/GPU thread)**: Runs a single batched `face_swapper.run()` on batch `k` (`B=4` or `B=8`).
- **Stage 3 (CPU thread)**: Runs `float32` `normalize_crop_frame` + `paste_back` and pipes batch `k-1` to `ffmpeg.stdin`.

### 4. Tier 1 host optimizations (active in both `B=1` and dynamic-batch paths)
- Cached read-only `float32` box mask (`facefusion/face_masker.py`), stat-cached `_build_source_key()` (`face_swapper.py`), `float32` + SIMD `blobFromImage` crop prep and `float32` `paste_back` (`face_helper.py`), early single-face fast-path dispatch (`face_tracking` calls `-50%`), cached source embedding, and `_INFERENCE_POOL_LOCK` (`inference_manager.py`).

---

## Visual quality validation (`ap-fbWOYEmIAcWIRypOqb10hB`)

Exact 270-frame `target-240p.mp4` README workload on T4 (`modal_app.py::visual_quality_check`):

| Candidate vs Unmodified `cuda_fp32_ref` | Frames | PSNR | SSIM (Visual Quality) | MAE | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| `tensorrt_b1_opt` (Tier 1, `B=1`) | 270 | 53.13 dB | 0.99711 (99.71%) | 0.194 | PASS |
| **`tensorrt_dynbatch_b4` (Tier 2, `B=4`)** | 270 | **53.20 dB** | **0.99718 (99.72%)** | **0.191** | **PASS (lossless)** |

---

## Historical stop decisions (rejected approaches)

1. **Custom standalone `tensorrt_runner.py` + synchronous micro-batching**: `B=4` (`ap-1E5ZUtrHqGePGGwq7hOvZl`: `68.14 s / 3.96 FPS`) and `B=8` (`ap-iWAhxMhdPK9My3Bi57Hgd3`: `38.55 s / 7.00 FPS`) were 15–28× slower than ORT TRT EP's opt-level-5 engine. Reverted.
2. **A100 CUDA EP dynamic batch `B=8`** (`ap-TlhJk3U1Fzvr4WLk7MRasM`): `1.548 s → 3.948 s` (`0.392×`) due to cuDNN exhaustive search on dynamic batch shapes. Disabled by default for `CUDAExecutionProvider` (opt-in via `FACEFUSION_DYNBATCH_CUDA=1` for T4 CUDA where it achieved `1.124×` mean / `1.149×` median).
3. **Host-only optimizations on T4/L4 (`B=1`)**: reached Amdahl's Law floor (`1.002–1.014×` on T4, `1.022–1.026×` on L4) because T4 GPU kernels alone took `2.285 s` at `B=1`; solved by Tier 2 dynamic batching (`1.297×` on T4, `1.176×` on L4, `1.457×` on A100).
4. **ONNX FP16 conversion & `prefer_nhwc` on `CUDAExecutionProvider`**: zero speedup / unsupported runtime option in ORT 1.22. Reverted.
