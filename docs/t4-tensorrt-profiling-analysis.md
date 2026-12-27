# T4 TensorRT profiling analysis

## Scope

This analysis uses the exact README video benchmark on Modal T4:

- source commit: `5659164e45ce855fb187ba3c1797b5b6af622b18`
- input: `.assets/examples/target-240p.mp4`
- resolution: 240p
- provider: TensorRT
- model: `hyperswap_1c_256`
- five warm benchmark cycles
- one captured measured request per profiler job
- execution threads: 8

Local copies of the raw artifacts are kept under the ignored
`profiling_artifacts/` directory:

- [`pytorch_trace.json`](../profiling_artifacts/t4_tensorrt_pytorch/t4-tensorrt-pytorch-20261227T123815Z-35a76872/pytorch_trace.json)
- [`operator_summary.txt`](../profiling_artifacts/t4_tensorrt_pytorch/t4-tensorrt-pytorch-20261227T123815Z-35a76872/operator_summary.txt)
- [`t4_tensorrt.nsys-rep`](../profiling_artifacts/t4_tensorrt_nsys/t4-tensorrt-nsys-20261227T124346Z-28e6ee16/t4_tensorrt.nsys-rep)
- [`t4_tensorrt.sqlite`](../profiling_artifacts/t4_tensorrt_nsys/t4-tensorrt-nsys-20261227T124346Z-28e6ee16/t4_tensorrt.sqlite)

The PyTorch trace contains 331,997 events and records CPU/CUDA activities,
shapes, and memory. Nsight Systems identified the GPU as Tesla T4, compute
capability 7.5, with 40 SMs. The capture used CUDA, NVTX, and OS runtime
tracing with CPU sampling disabled.

## Executive conclusion

The highest-confidence optimization is not a custom CUDA kernel. It is a
control-flow inefficiency in the existing single-face fast path:

1. `swap_faces_batch()` prepares scaled faces, tracking tokens, a crop, masks,
   and tiles.
2. For one face with pixel boost 1, it then immediately returns to `swap_face()`.
3. `swap_face()` performs its own tracking, crop, mask, and preprocessing work.

The stage counts are 540 for crop preprocessing and 540 for tracking over 270
frames, confirming two instrumented calls per frame in this one-face workload.
Moving the single-face fast-path check before batch preparation should remove
that discarded work while preserving the current `swap_face()` implementation.
This is the first experiment to run because it is local, maintainable, and
has a clear correctness oracle.

The second high-confidence opportunity is synchronization. Nsight recorded 540
`cudaStreamSynchronize` calls totaling 1,578.3 ms of host wait time, or 2.92 ms
per call on average. The custom TensorRT runner explicitly calls
`stream.synchronize()` after every `execute_async_v2()` in
`facefusion/tensorrt_runner.py`. Deferring synchronization to the first CPU
consumer, or synchronizing once after a group of same-stream operations, may
recover part of this time. It must be implemented with explicit stream and
buffer-lifetime validation; removing the call blindly is unsafe.

The remaining TensorRT compute is already using Turing Tensor Core and Myelin
fused kernels. There is no single dominant kernel to rewrite: the five largest
individual kernels account for 33.0% of aggregate kernel time, while the top
20 account for 75.8%. The practical near-term speedup path is therefore to
remove redundant host work and synchronization around the engine, then
re-profile. Manual PTX/CUTLASS replacement should not be the first move.

## Stage timings

The corrected PyTorch stage summary is the clearest source for host-stage
totals. These are sums across frame-worker invocations, not wall-clock totals;
the eight-thread streaming loop overlaps frame ranges. `face_swap_frame` is an
inclusive scope and contains nested crop, inference, and compositor ranges.

| Stage | Calls | Total host time | Mean per call |
| --- | ---: | ---: | ---: |
| Decode/resize | 270 | 24.06 ms | 0.089 ms |
| Face detection | 270 | 152.88 ms | 0.566 ms |
| Face tracking | 540 | 34.46 ms | 0.064 ms |
| Crop/preprocessing | 540 | 2,220.82 ms | 4.113 ms |
| Face-swap inference | 270 | 12,404.14 ms | 45.941 ms |
| Compositor/temporal | 270 | 633.99 ms | 2.348 ms |
| Encode | 270 | 119.84 ms | 0.444 ms |
| Face-swap frame, inclusive | 270 | 16,309.22 ms | 60.404 ms |

The Nsight NVTX ranges show the same ranking, with modest collection
overhead:

| Stage | Total host range time |
| --- | ---: |
| Face-swap inference | 13,508.28 ms |
| Crop/preprocessing | 2,654.20 ms |
| Compositor/temporal | 821.56 ms |
| Face detection | 197.24 ms |
| Encode | 174.55 ms |
| Decode/resize | 33.14 ms |
| Face tracking | 66.42 ms |

Do not add these rows to estimate total latency. The frame-worker ranges
overlap, and `face_swap_frame` already contains several rows.

## GPU and runtime evidence

Nsight SQLite aggregation reported 70,740 GPU kernel instances, 108 unique
kernel symbols, and 2,301.3 ms of summed kernel time for the captured range.
The largest kernel families were:

| Kernel family | Aggregate time | Share of summed kernel time | Interpretation |
| --- | ---: | ---: | --- |
| `sm75_xmma_*` | 1,126.2 ms | 48.9% | T4 Tensor Core convolution/GEMM tactics |
| `trt_turing_*` | 469.2 ms | 20.4% | TensorRT Turing/cuDNN tactics |
| `__myl_*` | 455.4 ms | 19.8% | TensorRT Myelin-fused graph kernels |
| `sm50_xmma_*` | 183.1 ms | 8.0% | Additional TensorRT kernels |
| Resize kernel | 38.3 ms | 1.7% | GPU resize work |

The top individual kernel is 8.68% of the aggregate kernel total. The top 5,
10, and 20 individual symbols account for 33.0%, 52.4%, and 75.8%
respectively. This distribution argues for graph-level or surrounding-runtime
optimization rather than replacing one obvious kernel.

Runtime overheads:

- 540 `cudaStreamSynchronize` calls: 1,578.3 ms total host wait.
- 70,740 kernel launches: roughly 423.4 ms aggregate launch API time across
  `cuLaunchKernel`, `cuLaunchKernelEx`, and `cudaLaunchKernel`.
- 1,080 asynchronous copies: 496 MB total, about 45.2 ms device copy time and
  145.9 ms CUDA API time.
- 4,321 device memsets: 2.55 GB written, but only 16.7 ms device time.
- 5,400 event records and 5,400 event waits: about 14.4 ms combined API time.

The copies are worth revisiting after crop preprocessing is cleaned up, but
they are not the first bottleneck at 240p. A fully GPU-resident crop,
normalization, compositor, and output path could remove host/device transfers,
but it is a larger change with visual-quality and stream-correctness risk.

## What is genuinely optimizable

### Priority 1: eliminate discarded single-face batch preparation

Change the order in `swap_faces_batch()` so the one-face, pixel-boost-1 branch
returns to `swap_face()` before building batch-only state. Validate that:

- crop/tracking stage counts drop from 540 to approximately 270;
- output frames remain pixel-equivalent or within the agreed visual-quality
  threshold;
- clean T4 TensorRT five-cycle latency improves, not just profiler timings;
- multi-face and pixel-boost paths remain unchanged.

This is the safest likely improvement because it removes work that the current
path computes and discards.

### Priority 2: remove unnecessary per-inference synchronization

The TensorRT runner currently synchronizes the current CuPy stream before
returning every output. A safer design is to keep operations on the same CUDA
stream and synchronize only immediately before a CPU readback such as
`cp.asnumpy`, or once after a group of same-stream outputs. The experiment must
include:

- no stale-output or race failures over repeated runs;
- output hash/visual comparison against the baseline;
- explicit synchronization at every CPU boundary;
- Nsight confirmation that stream wait time and launch gaps decrease.

This change could improve throughput without changing the model, but it has a
higher correctness risk than Priority 1.

### Priority 3: reduce remaining crop/preprocessing cost

After the dead batch work is removed, profile the remaining
`warp_face_by_face_landmark_5`, mask creation, pixel normalization, and host to
device preparation. Candidate changes include reusing invariant buffers,
reducing array copies, and keeping the crop tensor on the same CUDA stream.
Do not replace the warp or mask math until visual comparisons confirm at least
95% of current quality.

### Priority 4: consider CUDA Graphs only if the first three are insufficient

CUDA Graph capture could reduce repeated launch overhead for a fixed shape, but
the current path has dynamic batch shapes, per-frame tracking state, multiple
worker threads, and host-side postprocessing. It is a later experiment, not a
drop-in optimization. Capture must be isolated per stream/shape and validated
against graph recapture or fallback behavior.

## What is not worth optimizing first

- Decode/resize, encode, detection, and tracking are all small at this
  workload. They do not explain the gap and should not receive the first
  optimization effort.
- TensorRT's individual Turing/Myelin kernels are already the correct engine
  path for this model on T4. Replacing them manually is high effort and low
  confidence without a demonstrated tactic or occupancy problem.
- Changing resolution, detector settings, model, masks, temporal behavior, or
  encoder settings would violate the exact benchmark contract and/or change
  visual quality.
- Disabling the compositor or tracking may make the benchmark faster but would
  not preserve the requested quality target.
- INT8 quantization may reduce inference time, but it requires calibration and
  explicit visual-quality validation. It is not a safe assumption for the
  current target.
- The first profiled cycle includes startup/analysis effects and is not a
  clean steady-state comparison. Engine construction and model loading should
  be measured separately from the warm five-cycle benchmark.

## Profiling limitations

The PyTorch operator table correctly identifies CUDA kernels and copies, but
its `record_function` ranges do not provide complete wall-time coverage for
the worker-thread pipeline. Nsight NVTX ranges are the authoritative source
for cross-thread stage timing. All stage totals are inclusive per-call sums and
can overlap.

The installed Nsight Systems version generated a valid `.nsys-rep` and SQLite
database, but the requested `cudaapisum`, `gpukernsum`, and `nvtxppsum` report
aliases were unavailable in that version. The analysis above uses direct
queries against the exported SQLite tables, so this affects only the optional
text summary, not the raw trace or the measurements.

The current measurements are T4 reference measurements. Any optimization that
changes shared code must be revalidated on the A100 deployment target later;
T4 kernel tactics and launch behavior are not an A100 performance guarantee.

## Recommended next benchmark sequence

1. Baseline one clean detached T4 TensorRT five-cycle run without profiler.
2. Move the single-face fast-path check before batch preparation.
3. Run correctness and visual-quality checks, then repeat the clean T4 run.
4. Refactor/defer TensorRT synchronization with explicit CPU-boundary waits.
5. Repeat correctness, clean T4 benchmark, PyTorch trace, and Nsight trace.
6. Only then evaluate crop GPU residency or CUDA Graph capture.

## Post-optimization update (2026-12-27)

Implemented the host-side optimizations identified from this trace (cached static
`create_box_mask`, stat-cached `_build_source_key`, float32 + SIMD
`cv2.dnn.blobFromImage` crop prep, float32 `normalize_crop_frame` and
`paste_back`, early single-face fast-path before tracking/sorting, cached source
embedding in `forward_swap_face`, and thread-safe inference pool locking) with
**zero TensorRT cache rebuild**.

- **Post-optimization PyTorch Profiler** (`t4-tensorrt-pytorch-20261227T134816Z-851270ee`, App `ap-Dav90utVCkcq0muNq3CPi3`):
  - `crop_preprocessing`: **2,220.82 ms -> 1,046.61 ms (-52.9%)**
  - `face_tracking`: **540 calls (34.46 ms) -> 270 calls (22.02 ms) (-50% calls, -36.1% time)**
- **Clean 5-cycle same-container A/B benchmarks** (`modal_app.py::ab_benchmark`, `FACEFUSION_HOST_OPT=0` vs `1` on the exact same physical GPU container, reusing prebuilt TRT caches):
  - **T4** (`cpu=1`: `2.43 s -> 2.42 s`, **1.002×**; `cpu=2`: `2.64 s -> 2.60 s`, **1.014×** — GPU-bound by `2.285 s` merged T4 kernels; the earlier `3.00 s -> 2.44 s` delta was a first-build vs warm-cache-reuse artifact)
  - **L4** (`cpu=1`: `1.69 s -> 1.65 s`, **1.022×**; `cpu=2`: `1.85 s -> 1.81 s`, **1.026×** — mostly GPU-bound)
  - **A100-40GB** (`cpu=1`: `1.44 s -> 1.13 s`, **1.274×**; `cpu=2`: `1.42 s -> 1.10 s`, **1.287×**, reaching **245.34 FPS** — host CPU-bound, so host optimizations deliver a true ~1.28× speedup)
- **Visual quality** (`ap-lGAa0CMOqfSkTbjn8L3ERf`, `ap-5BTxdaIJ9hEqgaAzB7UlZ4`):
  - `tensorrt_opt` vs `cuda_fp32_ref` across 270 frames: **53.09–53.14 dB PSNR, 99.71% SSIM, 0.194–0.197 MAE**.

See [`docs/t4-optimization-stop-report.md`](t4-optimization-stop-report.md) for
the full Amdahl's Law analysis and documented stop decisions for the custom
`tensorrt_runner.py` / micro-batching and CUDA EP investigations.
