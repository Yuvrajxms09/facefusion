# T4 TensorRT profiling analysis

## Scope

This analysis uses the exact README video benchmark on Modal T4:

- source commit: `5659164e45ce855fb187ba3c1797b5b6af622b18`
- input: `.assets/examples/target-240p.mp4` (270 frames)
- resolution: 240p
- provider: TensorRT (`TensorrtExecutionProvider`)
- model: `hyperswap_1c_256` (static batch size `1`, two outputs: `output` and `mask`)
- five warm benchmark cycles, one captured measured request per profiler job
- execution threads: 8

Local copies of the raw baseline artifacts are kept under the ignored
`profiling_artifacts/` directory:

- [`pytorch_trace.json`](../profiling_artifacts/t4_tensorrt_pytorch/t4-tensorrt-pytorch-20261227T123815Z-35a76872/pytorch_trace.json)
- [`operator_summary.txt`](../profiling_artifacts/t4_tensorrt_pytorch/t4-tensorrt-pytorch-20261227T123815Z-35a76872/operator_summary.txt)
- [`t4_tensorrt.nsys-rep`](../profiling_artifacts/t4_tensorrt_nsys/t4-tensorrt-nsys-20261227T124346Z-28e6ee16/t4_tensorrt.nsys-rep)
- [`t4_tensorrt.sqlite`](../profiling_artifacts/t4_tensorrt_nsys/t4-tensorrt-nsys-20261227T124346Z-28e6ee16/t4_tensorrt.sqlite)

All captures (including the post-optimization PyTorch trace) are persisted in
the Modal Volume `facefusion-fast-profiles`:

- `t4-tensorrt-pytorch-20261227T123815Z-35a76872/` (baseline PyTorch trace)
- `t4-tensorrt-nsys-20261227T124346Z-28e6ee16/` (baseline Nsight Systems trace)
- `t4-tensorrt-pytorch-20261227T134816Z-851270ee/` (post-optimization PyTorch trace)

## Executive conclusion (verified by profiling & same-container A/B)

1. **T4 TensorRT is GPU-bound at `2.285 s` of merged GPU kernel busy time**
   (`70,740` kernel instances across 270 frames, `2,301.31 ms` summed kernel
   time, `1.01×` overlap factor, `2,600.58 ms` total kernel span in Nsight
   SQLite).
   - TensorRT is already using Turing FP16 Tensor Core (`sm75_xmma_*`,
     `trt_turing_h1688*`) and Myelin-fused (`__myl_*`) kernels. No single
     kernel dominates (top 1 = `8.68%`, top 5 = `33.0%`, top 20 = `75.8%`).
2. **Host-side bottlenecks were real and successfully cut in half**:
   - `_build_source_key()` opened and CRC32-hashed `source.jpg` + `source.mp3`
     from disk on every frame (540 disk reads + hashes per video).
   - `create_box_mask()` recomputed `cv2.GaussianBlur(256x256)` 270 times per
     video on a constant mask.
   - `prepare_crop_frame()`, `normalize_crop_frame()`, and `paste_back()`
     promoted 256×256 crops to `float64`.
   - `swap_faces_batch()` called `scale_face()`, `face_tracker.get_track_token()`,
     and sorted before dispatching single-face frames to `swap_face()`, which
     called `get_track_token()` a second time (`540` tracking calls for `270`
     frames; note that `crop_preprocessing`'s `540` count came from two
     separate `profiler.stage('crop_preprocessing')` blocks inside `swap_face()`).
   - After fixing these, post-optimization PyTorch profiling confirmed
     `crop_preprocessing` dropped **-52.9%** (`2,220.82 ms -> 1,046.61 ms`) and
     `face_tracking` calls dropped **-50%** (`540 -> 270`).
3. **Impact depends strictly on whether the GPU is slower or faster than host
   CPU time (verified by same-container A/B)**:
   - On **T4**, the 8 worker threads already hid most host CPU work behind the
     `2.285 s` GPU kernel floor, so true same-container speedup is only
     **`1.002×–1.014×`** (`2.43 s -> 2.42 s` at `cpu=1`, `2.64 s -> 2.60 s` at
     `cpu=2`).
   - On **L4**, still mostly GPU-bound: **`1.022×–1.026×`** (`1.69 s -> 1.65 s`
     at `cpu=1`, `1.85 s -> 1.81 s` at `cpu=2`).
   - On **A100-40GB**, GPU time is shorter than host CPU time, so across
     **10 alternating same-container 5-cycle A/B trials** (50 baseline + 50
     optimized cycles on `ap-dj3FGAbYrl1AnI74qOdkFE` and
     `ap-gK6bGVLhznxB0aq9apaBka`), the exact same host optimizations deliver a
     true **`1.118×`** speedup on TensorRT (`1.222 s -> 1.093 s`, **`221.38 ->
     247.02 FPS`**, 10/10 wins, 5.8× lower jitter) and **`1.091×`** on CUDA
     (`1.585 s -> 1.453 s`, `170.46 -> 185.88 FPS`, 10/10 wins).
4. **Only realistic lossless path for further T4 / L4 speedup**: rewrite
   `hyperswap_1c_256.onnx` for dynamic batch (`B=4/8`) + rebuild an
   opt-level-5 TensorRT FP16 engine + pipelined cross-frame batching.

## Stage timings: Baseline vs Post-Optimization (PyTorch Profiler on T4)

Host stage totals are sums across all 8 worker threads (not wall-clock totals,
since worker threads overlap; `face_swap_frame` is inclusive of nested crop,
inference, and compositor ranges):

| Stage | Baseline (`35a76872`) Calls / Total | Post-Opt (`851270ee`) Calls / Total | Change |
| --- | --- | --- | --- |
| `decode_resize` | 270 / 24.06 ms | 270 / 46.26 ms | Small; overlapped |
| `face_detection` | 270 / 152.88 ms | 270 / 179.35 ms | Small; overlapped |
| `face_tracking` | 540 / 34.46 ms | **270 / 22.02 ms** | **-50% calls / -36.1% time** |
| `crop_preprocessing` | 540 / 2,220.82 ms | 540 / **1,046.61 ms** | **-52.9% host time** |
| `face_swap_inference` | 270 / 12,404.14 ms | 270 / 14,445.31 ms | Thread queue wait on T4 GPU |
| `compositor_temporal` | 270 / 633.99 ms | 270 / 753.42 ms | Overlapped with GPU |
| `encode` | 270 / 119.84 ms | 270 / 157.59 ms | Overlapped with GPU |
| `face_swap_frame` (inclusive) | 270 / 16,309.22 ms | 270 / 17,040.55 ms | Inclusive of GPU wait |

## GPU and runtime evidence (Nsight Systems SQLite on T4)

From `t4_tensorrt.sqlite` (`t4-tensorrt-nsys-20261227T124346Z-28e6ee16`):

- **GPU busy vs span**: `70,740` kernel instances, `108` unique symbols;
  summed kernel time = `2,301.31 ms`, **merged GPU busy time = `2,285.21 ms`**,
  total kernel span = `2,600.58 ms` (`87.9%` busy, `315.37 ms` / `12.1%` idle).
- **Kernel families**:

| Kernel family | Aggregate time | Share of summed kernel time | Interpretation |
| --- | ---: | ---: | --- |
| `sm75_xmma_*` | 1,126.2 ms | 48.9% | T4 Tensor Core convolution/GEMM tactics |
| `trt_turing_*` | 469.2 ms | 20.4% | TensorRT Turing/cuDNN tactics |
| `__myl_*` | 455.4 ms | 19.8% | TensorRT Myelin-fused graph kernels |
| `sm50_xmma_*` | 183.1 ms | 8.0% | Additional TensorRT kernels |
| Resize kernel | 38.3 ms | 1.7% | GPU resize work |

- **CUDA runtime API overheads**:
  - `540` `cudaStreamSynchronize` calls (`1,578.3 ms` host wait across threads)
  - `70,740` kernel launches (`423.4 ms` API time)
  - `1,080` `cudaMemcpyAsync` calls (`496 MB`, `82.15 ms` device time, `145.9 ms` API time)
  - `4,321` device memsets (`16.7 ms` device time)

## Final same-container A/B validation

See [`docs/t4-optimization-stop-report.md`](t4-optimization-stop-report.md) for
the full same-container A/B table across T4, L4, and A100-40GB (`cpu=1` and
`cpu=2`), visual-quality verification (**99.71% SSIM / 53.09 dB PSNR**), and
formal stop decisions for T4 TensorRT (host-only), custom `tensorrt_runner.py`
micro-batching, and CUDA EP.
