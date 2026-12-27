from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal


APP_NAME = f"facefusion-fast{os.environ.get('FACEFUSION_MODAL_APP_SUFFIX', '')}"
VOLUME_NAME = "facefusion-fast-models"
PROFILE_VOLUME_NAME = "facefusion-fast-profiles"
GPU_TYPE = os.environ.get("FACEFUSION_MODAL_GPU", "A100-40GB")
CPU_COUNT = float(os.environ.get("FACEFUSION_MODAL_CPU", "2"))
BENCHMARK_PROVIDERS = os.environ.get("FACEFUSION_BENCHMARK_PROVIDERS", "cuda,tensorrt")
SOURCE_COMMIT = "5659164e45ce855fb187ba3c1797b5b6af622b18"
PORT = 7860
APP_ROOT = Path("/root/facefusion")
ASSETS_ROOT = APP_ROOT / ".assets"
TEMP_ROOT = ASSETS_ROOT / "runtime" / "temp"
JOBS_ROOT = ASSETS_ROOT / "runtime" / "jobs"
TRT_CACHE_ROOT = ASSETS_ROOT / "trt-cache"
DYNBATCH_ONNX_CACHE_ROOT = ASSETS_ROOT / "dynbatch-models"
DYNBATCH_SIZE = int(os.environ.get("FACEFUSION_DYNBATCH_SIZE", "4" if GPU_TYPE == "T4" else "8"))
TRT_DYNBATCH_CACHE_ROOT = ASSETS_ROOT / f"trt-dynbatch-cache-b{DYNBATCH_SIZE}"
PROFILE_ROOT = Path("/root/facefusion-profiles")

MODEL_VOLUME = modal.Volume.from_name(
	VOLUME_NAME,
	create_if_missing=True,
	version=2,
)
PROFILE_VOLUME = modal.Volume.from_name(
	PROFILE_VOLUME_NAME,
	create_if_missing=True,
	version=2,
)

IMAGE = (
	modal.Image.debian_slim(python_version="3.11")
	.apt_install(
		"curl",
		"ffmpeg",
		"libglib2.0-0",
		"libgl1",
		"libsm6",
		"libxext6",
		"libxrender1",
	)
	.uv_pip_install(requirements=["requirements-modal.txt"])
	.env(
		{
			"LD_LIBRARY_PATH": "/usr/local/lib/python3.11/site-packages/tensorrt_libs",
			"FACEFUSION_BENCHMARK_PROVIDERS": BENCHMARK_PROVIDERS,
			"FACEFUSION_MODAL_GPU": GPU_TYPE,
			"FACEFUSION_DYNBATCH": os.environ.get("FACEFUSION_DYNBATCH", "1"),
			"FACEFUSION_DYNBATCH_SIZE": str(DYNBATCH_SIZE),
			"FACEFUSION_DYNBATCH_CUDA": os.environ.get("FACEFUSION_DYNBATCH_CUDA", "0"),
			"FACEFUSION_AB_REPEATS": os.environ.get("FACEFUSION_AB_REPEATS", "5"),
		}
	)
	.add_local_dir(
		Path(__file__).parent,
		str(APP_ROOT),
		copy=True,
		ignore=[
			".assets",
			".git",
			".jobs",
			".caches",
			"__pycache__",
			"*.pyc",
			".DS_Store",
		],
	)
)

NSYS_IMAGE = IMAGE.run_commands(
	"set -eux; apt-get update; apt-get install -y --no-install-recommends ca-certificates curl gnupg; "
	"mkdir -p /usr/share/keyrings; "
	"curl -fsSL https://developer.download.nvidia.com/devtools/repos/ubuntu2204/amd64/nvidia.pub "
	"| gpg --dearmor -o /usr/share/keyrings/nvidia-devtools.gpg; "
	"echo 'deb [signed-by=/usr/share/keyrings/nvidia-devtools.gpg] "
	"https://developer.download.nvidia.com/devtools/repos/ubuntu2204/amd64/ /' "
	"> /etc/apt/sources.list.d/nvidia-devtools.list; "
	"apt-get update; apt-get install -y --no-install-recommends nsight-systems-cli; "
	"nsys --version"
)

app = modal.App(APP_NAME, image=IMAGE)


def _ensure_persistent_paths() -> None:
	for path in (ASSETS_ROOT / "models", TEMP_ROOT, JOBS_ROOT, TRT_CACHE_ROOT, DYNBATCH_ONNX_CACHE_ROOT, TRT_DYNBATCH_CACHE_ROOT):
		path.mkdir(parents=True, exist_ok=True)
	os.environ["FACEFUSION_TRT_CACHE_PATH"] = str(TRT_CACHE_ROOT)
	os.environ["FACEFUSION_DYNBATCH_ONNX_CACHE_PATH"] = str(DYNBATCH_ONNX_CACHE_ROOT)
	os.environ["FACEFUSION_TRT_DYNBATCH_CACHE_PATH"] = str(TRT_DYNBATCH_CACHE_ROOT)


def _readme_benchmark_args() -> list[str]:
	return [
		"--execution-device-ids",
		"0",
		"--execution-thread-count",
		"8",
		"--processors",
		"face_swapper",
		"--face-swapper-model",
		"hyperswap_1c_256",
		"--face-detector-angles",
		"0",
		"--face-detector-model",
		"retinaface",
		"--face-detector-size",
		"640x640",
		"--face-detector-score",
		"0.5",
		"--face-landmarker-score",
		"0.5",
		"--face-mask-blur",
		"0.7",
		"--face-mask-padding",
		"20",
		"16",
		"0",
		"16",
		"--face-mask-types",
		"box",
		"--face-selector-mode",
		"many",
		"--face-selector-order",
		"left-right",
		"--reference-face-distance",
		"0.6",
		"--temp-frame-format",
		"png",
		"--output-video-encoder",
		"libx264",
		"--output-video-quality",
		"99",
		"--output-video-preset",
		"ultrafast",
		"--output-audio-encoder",
		"aac",
		"--output-image-quality",
		"100",
		"--benchmark-resolutions",
		"240p",
		"--benchmark-cycle-count",
		"5",
		"--benchmark-mode",
		"warm",
	]


def _new_profile_run(provider: str, tool: str) -> tuple[str, Path, Path]:
	if GPU_TYPE != "T4":
		raise RuntimeError(
			f"{tool} profiling is T4-only; set FACEFUSION_MODAL_GPU=T4 (got {GPU_TYPE})"
		)
	run_id = f"t4-{provider}-{tool}-{time.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
	run_root = PROFILE_ROOT / run_id
	run_root.mkdir(parents=True, exist_ok=False)
	return run_id, run_root, run_root / "run.log"


def _write_profile_manifest(
	run_id: str,
	run_root: Path,
	provider: str,
	tool: str,
	command: list[str],
	status: str,
	started_at: float,
	error: str | None = None,
) -> None:
	artifacts = {}
	for path in sorted(run_root.iterdir()):
		if not path.is_file() or path.name == "manifest.json":
			continue
		hash_digest = hashlib.sha256(path.read_bytes()).hexdigest()
		artifacts[path.name] = {
			"bytes": path.stat().st_size,
			"sha256": hash_digest,
		}
	manifest = {
		"run_id": run_id,
		"status": status,
		"gpu": GPU_TYPE,
		"provider": provider,
		"tool": tool,
		"source_commit": SOURCE_COMMIT,
		"command": command,
		"started_unix": started_at,
		"finished_unix": time.time(),
		"artifacts": artifacts,
	}
	if error:
		manifest["error"] = error
	(run_root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


def _download_default_models() -> None:
	if str(APP_ROOT) not in sys.path:
		sys.path.insert(0, str(APP_ROOT))

	from facefusion import content_analyser, face_classifier, face_detector, face_landmarker, face_masker, face_recognizer, state_manager, voice_extractor
	from facefusion.download import conditional_download_hashes, conditional_download_sources
	from facefusion.processors.modules import face_swapper

	state_manager.init_item("download_providers", ["github", "huggingface"])
	state_manager.init_item("log_level", "info")

	model_groups = (
		(content_analyser, ("nsfw_1", "nsfw_2", "nsfw_3")),
		(face_classifier, ("fairface",)),
		(face_detector, ("yolo_face",)),
		(face_landmarker, ("2dfan4", "fan_68_5")),
		(face_masker, ("xseg_1", "bisenet_resnet_34")),
		(face_recognizer, ("arcface",)),
		(voice_extractor, ("kim_vocal_2",)),
		(face_swapper, ("hyperswap_1a_256",)),
	)

	hash_set = {}
	source_set = {}
	for module, model_names in model_groups:
		model_set = module.create_static_model_set("full")
		for model_name in model_names:
			model = model_set.get(model_name)
			if model is None:
				raise RuntimeError(f"Unknown model {model_name} in {module.__name__}")
			for component, model_hash in model.get("hashes", {}).items():
				hash_set[f"{module.__name__}:{model_name}:{component}"] = model_hash
			for component, model_source in model.get("sources", {}).items():
				source_set[f"{module.__name__}:{model_name}:{component}"] = model_source

	if not conditional_download_hashes(hash_set):
		raise RuntimeError("FaceFusion model hash validation failed")
	if not conditional_download_sources(source_set):
		raise RuntimeError("FaceFusion model download validation failed")


@app.function(
	image=IMAGE,
	gpu=GPU_TYPE,
	volumes={str(ASSETS_ROOT): MODEL_VOLUME},
	cpu=2,
	memory=4096,
	timeout=10 * 60,
)
def health_check() -> str:
	_ensure_persistent_paths()
	if str(APP_ROOT) not in sys.path:
		sys.path.insert(0, str(APP_ROOT))

	import cupy
	import onnxruntime
	import torch

	if not torch.cuda.is_available():
		raise RuntimeError("PyTorch cannot access the assigned CUDA device")
	if cupy.cuda.runtime.getDeviceCount() < 1:
		raise RuntimeError("CuPy cannot access the assigned CUDA device")
	if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
		raise RuntimeError("ONNX Runtime CUDAExecutionProvider is unavailable")

	required_models = (
		"2dfan4.onnx",
		"arcface_w600k_r50.onnx",
		"bisenet_resnet_34.onnx",
		"fairface.onnx",
		"fan_68_5.onnx",
		"hyperswap_1a_256.onnx",
		"kim_vocal_2.onnx",
		"nsfw_1.onnx",
		"nsfw_2.onnx",
		"nsfw_3.onnx",
		"xseg_1.onnx",
		"yoloface_8n.onnx",
	)
	missing_models = [name for name in required_models if not (ASSETS_ROOT / "models" / name).is_file()]
	if missing_models:
		raise RuntimeError(f"Missing required models: {', '.join(missing_models)}")

	result = subprocess.run(
		[sys.executable, "facefusion.py", "--help"],
		cwd=APP_ROOT,
		check=True,
		capture_output=True,
		text=True,
		env={**os.environ, "OMP_NUM_THREADS": "1"},
	)
	if "headless-run" not in result.stdout:
		raise RuntimeError("FaceFusion CLI help did not contain the expected commands")

	return f"GPU={torch.cuda.get_device_name(0)}; providers={onnxruntime.get_available_providers()}"


@app.function(
	image=IMAGE,
	gpu=GPU_TYPE,
	volumes={str(ASSETS_ROOT): MODEL_VOLUME},
	cpu=2,
	memory=4096,
	timeout=60 * 60,
)
def sample_e2e_test() -> str:
	"""Run one real GPU inference using FaceFusion's documented sample media."""
	_ensure_persistent_paths()
	if str(APP_ROOT) not in sys.path:
		sys.path.insert(0, str(APP_ROOT))

	from facefusion import state_manager
	from facefusion.download import conditional_download, resolve_download_url

	examples_root = ASSETS_ROOT / "examples"
	examples_root.mkdir(parents=True, exist_ok=True)
	state_manager.init_item("download_providers", ["github", "huggingface"])
	state_manager.init_item("log_level", "info")
	conditional_download(
		str(examples_root),
		[
			resolve_download_url("examples-3.0.0", "source.jpg"),
			resolve_download_url("examples-3.0.0", "target-240p.mp4"),
		],
	)

	output_path = ASSETS_ROOT / "runtime" / "sample-e2e-output.mp4"
	command = [
		sys.executable,
		"facefusion.py",
		"headless-run",
		"--source-paths",
		str(examples_root / "source.jpg"),
		"--target-path",
		str(examples_root / "target-240p.mp4"),
		"--output-path",
		str(output_path),
		"--temp-path",
		str(TEMP_ROOT),
		"--jobs-path",
		str(JOBS_ROOT),
		"--processors",
		"face_swapper",
		"--execution-providers",
		"cuda",
		"--execution-device-ids",
		"0",
		"--execution-thread-count",
		"8",
		"--face-swapper-model",
		"hyperswap_1a_256",
		"--output-video-encoder",
		"libx264",
		"--output-video-preset",
		"ultrafast",
	]
	environment = os.environ.copy()
	environment["OMP_NUM_THREADS"] = "1"

	try:
		result = subprocess.run(
			command,
			cwd=APP_ROOT,
			check=True,
			capture_output=True,
			text=True,
			env=environment,
		)
		if not output_path.is_file() or output_path.stat().st_size == 0:
			raise RuntimeError(f"FaceFusion completed without a valid output: {output_path}")

		probe = subprocess.run(
			[
				"ffprobe",
				"-v",
				"error",
				"-show_entries",
				"format=duration,size",
				"-of",
				"default=noprint_wrappers=1",
				str(output_path),
			],
			check=True,
			capture_output=True,
			text=True,
		)
		summary = (
			f"output={output_path}; bytes={output_path.stat().st_size}; "
			f"ffprobe={probe.stdout.strip()}\n{result.stdout}{result.stderr}"
		)
		print(summary)
		return summary
	finally:
		MODEL_VOLUME.commit()


@app.function(
	image=IMAGE,
	gpu=GPU_TYPE,
	volumes={str(ASSETS_ROOT): MODEL_VOLUME},
	cpu=CPU_COUNT,
	memory=4096,
	timeout=3 * 60 * 60,
)
def ab_repeated_benchmark() -> str:
	"""Run N alternating same-container A/B pairs (B/O, O/B, ...) to measure true non-inflated speedup."""
	_ensure_persistent_paths()
	os.chdir(APP_ROOT)
	import re
	import statistics
	import torch

	repeats = int(os.environ.get("FACEFUSION_AB_REPEATS", "5"))
	common_args = _readme_benchmark_args()
	requested_providers = {
		provider.strip().lower()
		for provider in BENCHMARK_PROVIDERS.split(",")
		if provider.strip()
	}
	providers = tuple(provider for provider in ("cuda", "tensorrt") if provider in requested_providers)
	if not providers:
		raise ValueError("FACEFUSION_BENCHMARK_PROVIDERS must include cuda and/or tensorrt")

	opt_dynbatch = os.environ.get("FACEFUSION_DYNBATCH", "0")
	gpu_name = torch.cuda.get_device_name(0)
	print(f"=== REPEATED ALTERNATING A/B: GPU={GPU_TYPE} ({gpu_name}), CPU={CPU_COUNT}, repeats={repeats}, opt_dynbatch={opt_dynbatch} (B={DYNBATCH_SIZE}), providers={providers} ===", flush=True)

	row_re = re.compile(
		r"\|\s*\.assets/examples/target-240p\.mp4\s*\|\s*5\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|"
	)

	data: dict[str, dict[str, list[tuple[float, float]]]] = {
		p: {"0": [], "1": []} for p in providers
	}

	try:
		for provider in providers:
			for trial in range(repeats):
				order = (("BASELINE", "0"), ("OPTIMIZED", "1")) if trial % 2 == 0 else (("OPTIMIZED", "1"), ("BASELINE", "0"))
				for label, host_opt in order:
					cmd = [
						sys.executable,
						"facefusion.py",
						"benchmark",
						"--execution-providers",
						provider,
						*common_args,
					]
					dyn_flag = opt_dynbatch if host_opt == "1" else "0"
					env = {
						**os.environ,
						"OMP_NUM_THREADS": "1",
						"FACEFUSION_HOST_OPT": host_opt,
						"FACEFUSION_DYNBATCH": dyn_flag,
					}
					res = subprocess.run(cmd, cwd=APP_ROOT, check=False, capture_output=True, text=True, env=env, timeout=60 * 60)
					if res.returncode != 0:
						print(res.stdout[-2000:], res.stderr[-2000:], flush=True)
						raise RuntimeError(f"Trial {trial+1} {label} {provider} failed with exit code {res.returncode}")
					m = row_re.search(res.stdout + "\n" + res.stderr)
					if not m:
						raise RuntimeError(f"Could not parse benchmark row for trial {trial+1} {label} {provider}")
					avg_s, _, _, fps = float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
					data[provider][host_opt].append((avg_s, fps))
					print(f"[{provider}] trial={trial+1}/{repeats} {label:9s} (dyn={dyn_flag}) -> avg={avg_s:.2f}s, fps={fps:.2f}", flush=True)
	finally:
		if opt_dynbatch in ("1", "true", "True"):
			MODEL_VOLUME.commit()

	summary_lines = [f"\n=== SUMMARY ({GPU_TYPE}, CPU={CPU_COUNT}, {repeats} paired 5-cycle trials) ==="]
	for provider in providers:
		b_lat = [x[0] for x in data[provider]["0"]]
		b_fps = [x[1] for x in data[provider]["0"]]
		o_lat = [x[0] for x in data[provider]["1"]]
		o_fps = [x[1] for x in data[provider]["1"]]
		paired_sp = [o / b for b, o in zip(b_fps, o_fps)]
		summary_lines.append(
			f"{provider.upper():8s} | "
			f"BASE avg={statistics.mean(b_lat):.3f}s (med={statistics.median(b_lat):.3f}s, {statistics.mean(b_fps):.2f} FPS) | "
			f"OPT avg={statistics.mean(o_lat):.3f}s (med={statistics.median(o_lat):.3f}s, {statistics.mean(o_fps):.2f} FPS) | "
			f"Paired Speedup: mean={statistics.mean(paired_sp):.4f}x, med={statistics.median(paired_sp):.4f}x, "
			f"min={min(paired_sp):.4f}x, max={max(paired_sp):.4f}x"
		)
	summary = "\n".join(summary_lines)
	print(summary, flush=True)
	return summary


@app.function(
	image=IMAGE,
	gpu=GPU_TYPE,
	volumes={str(ASSETS_ROOT): MODEL_VOLUME},
	cpu=CPU_COUNT,
	memory=4096,
	timeout=3 * 60 * 60,
)
def ab_benchmark() -> str:
	"""Run baseline (FACEFUSION_HOST_OPT=0) and optimized (FACEFUSION_HOST_OPT=1) back-to-back on the exact same GPU/CPU container."""
	_ensure_persistent_paths()
	os.chdir(APP_ROOT)
	import torch

	common_args = _readme_benchmark_args()
	requested_providers = {
		provider.strip().lower()
		for provider in BENCHMARK_PROVIDERS.split(",")
		if provider.strip()
	}
	providers = tuple(provider for provider in ("cuda", "tensorrt") if provider in requested_providers)
	if not providers:
		raise ValueError("FACEFUSION_BENCHMARK_PROVIDERS must include cuda and/or tensorrt")

	gpu_name = torch.cuda.get_device_name(0)
	print(f"=== A/B BENCHMARK: GPU={GPU_TYPE} ({gpu_name}), CPU={CPU_COUNT}, providers={providers} ===", flush=True)
	results = []
	for label, host_opt in (("BASELINE", "0"), ("OPTIMIZED", "1")):
		for provider in providers:
			print(f"\n>>> [{label}] GPU={GPU_TYPE} CPU={CPU_COUNT} provider={provider}", flush=True)
			command = [
				sys.executable,
				"facefusion.py",
				"benchmark",
				"--execution-providers",
				provider,
				*common_args,
			]
			env = {**os.environ, "OMP_NUM_THREADS": "1", "FACEFUSION_HOST_OPT": host_opt}
			res = subprocess.run(command, cwd=APP_ROOT, check=False, env=env, stdout=sys.stdout, stderr=sys.stderr, timeout=2 * 60 * 60)
			if res.returncode != 0:
				raise RuntimeError(f"A/B {label} {provider} failed with exit code {res.returncode}")
			results.append(f"[{label}] {GPU_TYPE} cpu={CPU_COUNT} {provider}: ok")
	return "\n".join(results)


@app.function(
	image=IMAGE,
	gpu=GPU_TYPE,
	volumes={str(ASSETS_ROOT): MODEL_VOLUME},
	cpu=CPU_COUNT,
	memory=4096,
	timeout=3 * 60 * 60,
)
def readme_benchmarks() -> str:
	"""Run the README's 240p CUDA and TensorRT benchmarks on the configured GPU."""
	_ensure_persistent_paths()
	os.chdir(APP_ROOT)
	import onnxruntime

	if "TensorrtExecutionProvider" not in onnxruntime.get_available_providers():
		raise RuntimeError(
			"TensorRTExecutionProvider is unavailable: "
			f"{onnxruntime.get_available_providers()}"
		)

	common_args = _readme_benchmark_args()
	environment = {**os.environ, "OMP_NUM_THREADS": "1"}
	results = []
	requested_providers = {
		provider.strip().lower()
		for provider in BENCHMARK_PROVIDERS.split(",")
		if provider.strip()
	}
	providers = tuple(provider for provider in ("cuda", "tensorrt") if provider in requested_providers)
	if not providers:
		raise ValueError("FACEFUSION_BENCHMARK_PROVIDERS must include cuda and/or tensorrt")

	try:
		for provider in providers:
			command = [
				sys.executable,
				"facefusion.py",
				"benchmark",
				"--execution-providers",
				provider,
				*common_args,
			]
			print(f"[{provider}] starting")
			try:
				result = subprocess.run(
					command,
					cwd=APP_ROOT,
					check=False,
					env=environment,
					stdout=sys.stdout,
					stderr=sys.stderr,
						timeout=2 * 60 * 60,
				)
			except subprocess.TimeoutExpired as exception:
					raise RuntimeError(
						f"README {provider} benchmark exceeded the 2-hour limit"
					) from exception
			if result.returncode != 0:
				raise RuntimeError(f"README {provider} benchmark failed with exit code {result.returncode}")
			results.append(f"[{provider}] completed successfully")
		return "\n".join(results)
	finally:
		MODEL_VOLUME.commit()


@app.function(
	image=IMAGE,
	gpu=GPU_TYPE,
	volumes={str(ASSETS_ROOT): MODEL_VOLUME, str(PROFILE_ROOT): PROFILE_VOLUME},
	cpu=2,
	memory=4096,
	timeout=3 * 60 * 60,
)
def pytorch_profile() -> str:
	"""Capture one warmed TensorRT README request with PyTorch Profiler on T4."""
	_ensure_persistent_paths()
	PROFILE_ROOT.mkdir(parents=True, exist_ok=True)
	os.chdir(APP_ROOT)
	run_id, run_root, log_path = _new_profile_run("tensorrt", "pytorch")
	trace_path = run_root / "pytorch_trace.json"
	operator_summary_path = run_root / "operator_summary.txt"
	stage_summary_path = run_root / "stage_summary.json"
	command = [
		sys.executable,
		"facefusion.py",
		"benchmark",
		"--execution-providers",
		"tensorrt",
		*_readme_benchmark_args(),
	]
	environment = {
		**os.environ,
		"OMP_NUM_THREADS": "1",
		"FACEFUSION_PROFILE": "1",
		"FACEFUSION_PYTORCH_TRACE_PATH": str(trace_path),
		"FACEFUSION_OPERATOR_SUMMARY_PATH": str(operator_summary_path),
		"FACEFUSION_STAGE_SUMMARY_PATH": str(stage_summary_path),
	}
	started_at = time.time()
	status = "failed"
	error = None
	try:
		with log_path.open("w") as log_file:
			result = subprocess.run(
				command,
				cwd=APP_ROOT,
				env=environment,
				stdout=log_file,
				stderr=subprocess.STDOUT,
				check=False,
				timeout=2 * 60 * 60,
			)
		if result.returncode != 0:
			raise RuntimeError(f"PyTorch Profiler benchmark failed with exit code {result.returncode}")
		for artifact in (trace_path, operator_summary_path, stage_summary_path):
			if not artifact.is_file() or artifact.stat().st_size == 0:
				raise RuntimeError(f"Profiler did not produce a valid artifact: {artifact.name}")
		status = "completed"
		return f"run_id={run_id}; profile_dir={run_root}; trace={trace_path}"
	except Exception as exc:
		error = repr(exc)
		raise
	finally:
		_write_profile_manifest(run_id, run_root, "tensorrt", "pytorch", command, status, started_at, error)
		PROFILE_VOLUME.commit()
		MODEL_VOLUME.commit()


@app.function(
	image=NSYS_IMAGE,
	gpu=GPU_TYPE,
	volumes={str(ASSETS_ROOT): MODEL_VOLUME, str(PROFILE_ROOT): PROFILE_VOLUME},
	cpu=2,
	memory=4096,
	timeout=3 * 60 * 60,
)
def nsight_systems_profile() -> str:
	"""Capture one warmed TensorRT README request with Nsight Systems on T4."""
	_ensure_persistent_paths()
	PROFILE_ROOT.mkdir(parents=True, exist_ok=True)
	os.chdir(APP_ROOT)
	run_id, run_root, log_path = _new_profile_run("tensorrt", "nsys")
	report_base = run_root / "t4_tensorrt"
	report_path = Path(f"{report_base}.nsys-rep")
	stage_summary_path = run_root / "stage_summary.json"
	stats_log_path = run_root / "nsys_stats.log"
	command = [
		"nsys",
		"profile",
		"--force-overwrite=true",
		"--trace=cuda,nvtx,osrt",
		"--sample=none",
		"--cpuctxsw=none",
		"--capture-range=cudaProfilerApi",
		"--capture-range-end=stop",
		"--output",
		str(report_base),
		sys.executable,
		"facefusion.py",
		"benchmark",
		"--execution-providers",
		"tensorrt",
		*_readme_benchmark_args(),
	]
	environment = {
		**os.environ,
		"OMP_NUM_THREADS": "1",
		"FACEFUSION_PROFILE": "1",
		"FACEFUSION_NSYS_CAPTURE": "1",
		"FACEFUSION_STAGE_SUMMARY_PATH": str(stage_summary_path),
	}
	started_at = time.time()
	status = "failed"
	error = None
	try:
		with log_path.open("w") as log_file:
			result = subprocess.run(
				command,
				cwd=APP_ROOT,
				env=environment,
				stdout=log_file,
				stderr=subprocess.STDOUT,
				check=False,
				timeout=2 * 60 * 60,
			)
		if result.returncode != 0:
			raise RuntimeError(f"Nsight Systems benchmark failed with exit code {result.returncode}")
		if not report_path.is_file() or report_path.stat().st_size == 0:
			raise RuntimeError(f"Nsight Systems did not produce {report_path.name}")
		with stats_log_path.open("w") as stats_file:
			stats_result = subprocess.run(
				[
					"nsys",
					"stats",
					"--report",
					"cudaapisum,gpukernsum,nvtxppsum",
					"--format",
					"csv",
					str(report_path),
				],
				cwd=APP_ROOT,
				stdout=stats_file,
				stderr=subprocess.STDOUT,
				check=False,
			)
			if stats_result.returncode != 0:
				print(f"nsys stats returned {stats_result.returncode}; raw report was preserved")
		status = "completed"
		return f"run_id={run_id}; profile_dir={run_root}; report={report_path}"
	except Exception as exc:
		error = repr(exc)
		raise
	finally:
		_write_profile_manifest(run_id, run_root, "tensorrt", "nsys", command, status, started_at, error)
		PROFILE_VOLUME.commit()
		MODEL_VOLUME.commit()


@app.function(
	image=IMAGE,
	gpu=GPU_TYPE,
	volumes={str(ASSETS_ROOT): MODEL_VOLUME},
	cpu=2,
	memory=4096,
	timeout=30 * 60,
)
def visual_quality_check() -> str:
	"""Compare visual quality (PSNR & SSIM) on the exact README 240p workload across CUDA FP32, CUDA FP16, and TensorRT."""
	_ensure_persistent_paths()
	os.chdir(APP_ROOT)
	import cv2
	import numpy as np

	examples_root = ASSETS_ROOT / "examples"
	run_dir = ASSETS_ROOT / "runtime" / f"vq-{uuid.uuid4().hex[:8]}"
	run_dir.mkdir(parents=True, exist_ok=True)

	base_args = [
		"--source-paths", str(examples_root / "source.jpg"),
		"--target-path", str(examples_root / "target-240p.mp4"),
		"--temp-path", str(TEMP_ROOT),
		"--jobs-path", str(JOBS_ROOT),
		"--execution-device-ids", "0",
		"--execution-thread-count", "8",
		"--processors", "face_swapper",
		"--face-swapper-model", "hyperswap_1c_256",
		"--face-detector-angles", "0",
		"--face-detector-model", "retinaface",
		"--face-detector-size", "640x640",
		"--face-detector-score", "0.5",
		"--face-landmarker-score", "0.5",
		"--face-mask-blur", "0.7",
		"--face-mask-padding", "20", "16", "0", "16",
		"--face-mask-types", "box",
		"--face-selector-mode", "many",
		"--face-selector-order", "left-right",
		"--reference-face-distance", "0.6",
		"--output-video-encoder", "libx264",
		"--output-video-quality", "99",
		"--output-video-preset", "ultrafast",
		"--output-audio-encoder", "aac",
	]

	outputs: dict[str, Path] = {}
	for label, provider, host_opt, dynbatch in (
		("cuda_fp32_ref", "cuda", "0", "0"),
		("tensorrt_b1_opt", "tensorrt", "1", "0"),
		("tensorrt_dynbatch_b4", "tensorrt", "1", "1"),
	):
		out_path = run_dir / f"{label}.mp4"
		env = {
			**os.environ,
			"OMP_NUM_THREADS": "1",
			"FACEFUSION_HOST_OPT": host_opt,
			"FACEFUSION_DYNBATCH": dynbatch,
			"FACEFUSION_DYNBATCH_SIZE": "4",
			"FACEFUSION_TRT_DYNBATCH_CACHE_PATH": str(ASSETS_ROOT / "trt-dynbatch-cache-b4"),
		}
		cmd = [
			sys.executable, "facefusion.py", "headless-run",
			"--execution-providers", provider,
			"--output-path", str(out_path),
			*base_args,
		]
		subprocess.run(cmd, cwd=APP_ROOT, check=True, env=env)
		outputs[label] = out_path

	def _read_frames(path: Path) -> list[np.ndarray]:
		cap = cv2.VideoCapture(str(path))
		frames = []
		while True:
			ok, frame = cap.read()
			if not ok:
				break
			frames.append(frame)
		cap.release()
		return frames

	def _ssim_frame(a: np.ndarray, b: np.ndarray) -> float:
		a_f = a.astype(np.float64)
		b_f = b.astype(np.float64)
		c1 = (0.01 * 255.0) ** 2
		c2 = (0.03 * 255.0) ** 2
		mu_a = cv2.GaussianBlur(a_f, (11, 11), 1.5)
		mu_b = cv2.GaussianBlur(b_f, (11, 11), 1.5)
		sigma_a2 = cv2.GaussianBlur(a_f * a_f, (11, 11), 1.5) - mu_a * mu_a
		sigma_b2 = cv2.GaussianBlur(b_f * b_f, (11, 11), 1.5) - mu_b * mu_b
		sigma_ab = cv2.GaussianBlur(a_f * b_f, (11, 11), 1.5) - mu_a * mu_b
		num = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
		den = (mu_a * mu_a + mu_b * mu_b + c1) * (sigma_a2 + sigma_b2 + c2)
		return float(np.mean(num / den))

	def _compare(ref: list[np.ndarray], cand: list[np.ndarray]) -> tuple[float, float, float]:
		n = min(len(ref), len(cand))
		psnrs, ssims, maes = [], [], []
		for i in range(0, n, 5):
			r, c = ref[i], cand[i]
			mse = float(np.mean((r.astype(np.float64) - c.astype(np.float64)) ** 2))
			psnrs.append(100.0 if mse == 0.0 else 10.0 * np.log10((255.0 ** 2) / mse))
			ssims.append(_ssim_frame(r, c))
			maes.append(float(np.mean(np.abs(r.astype(np.float64) - c.astype(np.float64)))))
		return float(np.mean(psnrs)), float(np.mean(ssims)), float(np.mean(maes))

	ref_frames = _read_frames(outputs["cuda_fp32_ref"])
	lines = [f"ref_frames={len(ref_frames)}"]
	for label in ("tensorrt_b1_opt", "tensorrt_dynbatch_b4"):
		cand_frames = _read_frames(outputs[label])
		psnr, ssim, mae = _compare(ref_frames, cand_frames)
		lines.append(f"{label} vs cuda_fp32_ref: frames={len(cand_frames)}, PSNR={psnr:.2f} dB, SSIM={ssim:.5f} ({ssim*100:.2f}%), MAE={mae:.3f}")
	summary = "\n".join(lines)
	print(summary)
	return summary


@app.function(
	image=IMAGE,
	volumes={str(ASSETS_ROOT): MODEL_VOLUME},
	cpu=2,
	memory=4096,
	timeout=60 * 60,
)
def prepare_assets() -> None:
	"""Download only the models used by the default FaceFusion UI configuration."""
	_ensure_persistent_paths()
	os.chdir(APP_ROOT)
	_download_default_models()
	MODEL_VOLUME.commit()


@app.function(
	image=IMAGE,
	gpu=GPU_TYPE,
	volumes={str(ASSETS_ROOT): MODEL_VOLUME},
	min_containers=0,
	max_containers=1,
	scaledown_window=60,
	timeout=24 * 60 * 60,
)
@modal.web_server(port=PORT, startup_timeout=15 * 60)
def serve_facefusion() -> None:
	_ensure_persistent_paths()

	environment = os.environ.copy()
	environment.update(
		{
			"GRADIO_ANALYTICS_ENABLED": "0",
			"GRADIO_SERVER_NAME": "0.0.0.0",
			"GRADIO_SERVER_PORT": str(PORT),
			"OMP_NUM_THREADS": "1",
		}
	)

	subprocess.Popen(
		[
			sys.executable,
			"facefusion.py",
			"run",
			"--ui-layouts",
			"default",
			"--temp-path",
			str(TEMP_ROOT),
			"--jobs-path",
			str(JOBS_ROOT),
			"--execution-thread-count",
			"8",
		],
		cwd=APP_ROOT,
		env=environment,
	)
