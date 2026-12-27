import json
import os
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter
from typing import Dict, Iterator, Optional

from facefusion import logger

_LOCK = threading.Lock()
_METRICS: Dict[str, float] = {
    'frames': 0.0,
    'detector_ms': 0.0,
    'landmarker_ms': 0.0,
    'recognizer_ms': 0.0,
    'classifier_ms': 0.0,
    'swapper_onnx_ms': 0.0,
    'swapper_paste_ms': 0.0,
    'swapper_seq_ms': 0.0,
}
_STAGE_METRICS: Dict[str, Dict[str, float]] = {}


def _is_enabled() -> bool:
	return os.environ.get('FACEFUSION_PROFILE', '').lower() in { '1', 'true', 'yes' }


def _torch_module():
	try:
		import torch
		return torch
	except Exception:
		return None


@contextmanager
def stage(name: str) -> Iterator[None]:
	if not _is_enabled():
		yield
		return

	torch = _torch_module()
	record_scope = torch.profiler.record_function(name) if torch is not None else nullcontext()
	nvtx_enabled = bool(torch is not None and torch.cuda.is_available())
	if nvtx_enabled:
		torch.cuda.nvtx.range_push(name)
	start_time = perf_counter()
	try:
		with record_scope:
			yield
	finally:
		elapsed_ms = (perf_counter() - start_time) * 1000.0
		with _LOCK:
			metric = _STAGE_METRICS.setdefault(name, { 'count': 0.0, 'total_ms': 0.0, 'min_ms': float('inf'), 'max_ms': 0.0 })
			metric['count'] += 1.0
			metric['total_ms'] += elapsed_ms
			metric['min_ms'] = min(metric['min_ms'], elapsed_ms)
			metric['max_ms'] = max(metric['max_ms'], elapsed_ms)
		if nvtx_enabled:
			torch.cuda.nvtx.range_pop()


def reset_stage_metrics() -> None:
	with _LOCK:
		_STAGE_METRICS.clear()


def _stage_snapshot() -> Dict[str, Dict[str, float]]:
	with _LOCK:
		return { name: dict(values) for name, values in _STAGE_METRICS.items() }


def _write_operator_summary(active_profile: object, path: Path) -> None:
	table = active_profile.key_averages().table(
		sort_by='cuda_time_total' if _torch_module().cuda.is_available() else 'cpu_time_total',
		row_limit=50
	)
	path.write_text(table)


@contextmanager
def capture_request() -> Iterator[None]:
	"""Capture one already-warmed request when profiling is explicitly enabled."""
	reset_stage_metrics()
	torch = _torch_module()
	trace_path = os.environ.get('FACEFUSION_PYTORCH_TRACE_PATH')
	operator_summary_path = os.environ.get('FACEFUSION_OPERATOR_SUMMARY_PATH')
	nsight_capture = os.environ.get('FACEFUSION_NSYS_CAPTURE') == '1'
	profile_enabled = bool(trace_path or operator_summary_path)
	active_profile: Optional[object] = None

	if profile_enabled or nsight_capture:
		if profile_enabled and torch is None:
			raise RuntimeError('PyTorch Profiler requested but PyTorch is unavailable')
		if profile_enabled:
			activities = [ torch.profiler.ProfilerActivity.CPU ]
			if torch.cuda.is_available():
				activities.append(torch.profiler.ProfilerActivity.CUDA)
			active_profile = torch.profiler.profile(
				activities=activities,
				record_shapes=True,
				profile_memory=True,
				with_stack=os.environ.get('FACEFUSION_PROFILE_WITH_STACK') == '1'
			)

		try:
			profile_scope = active_profile if active_profile is not None else nullcontext()
			with profile_scope:
				if nsight_capture and torch.cuda.is_available():
					torch.cuda.profiler.start()
				yield
		finally:
			if nsight_capture and torch is not None and torch.cuda.is_available():
				torch.cuda.profiler.stop()
	else:
		try:
			yield
		finally:
			pass

	if active_profile is not None:
		if trace_path:
			trace = Path(trace_path)
			trace.parent.mkdir(parents=True, exist_ok=True)
			active_profile.export_chrome_trace(str(trace))
		if operator_summary_path:
			summary = Path(operator_summary_path)
			summary.parent.mkdir(parents=True, exist_ok=True)
			_write_operator_summary(active_profile, summary)

	stage_path = os.environ.get('FACEFUSION_STAGE_SUMMARY_PATH')
	if stage_path:
		output = Path(stage_path)
		output.parent.mkdir(parents=True, exist_ok=True)
		output.write_text(json.dumps({ 'stages': _stage_snapshot() }, indent=2, sort_keys=True))

def add(name: str, ms: float) -> None:
    with _LOCK:
        _METRICS[name] = _METRICS.get(name, 0.0) + float(ms)

def inc_frames(n: int = 1) -> None:
    add('frames', float(n))

def get_and_reset() -> Dict[str, float]:
    with _LOCK:
        snapshot = dict(_METRICS)
        for k in _METRICS.keys():
            _METRICS[k] = 0.0
        return snapshot

def log_summary(context: str = 'job') -> None:
    m = get_and_reset()
    frames = max(1.0, m.get('frames', 0.0))
    def pf(key: str) -> float:
        return m.get(key, 0.0)
    logger.info(
        f"[profiler] context={context} frames={int(frames)} "
        f"detector_total_ms={pf('detector_ms'):.1f} per_frame={pf('detector_ms')/frames:.2f} "
        f"landmarker_total_ms={pf('landmarker_ms'):.1f} per_frame={pf('landmarker_ms')/frames:.2f} "
        f"recognizer_total_ms={pf('recognizer_ms'):.1f} per_frame={pf('recognizer_ms')/frames:.2f} "
        f"classifier_total_ms={pf('classifier_ms'):.1f} per_frame={pf('classifier_ms')/frames:.2f} "
        f"swapper_onnx_total_ms={pf('swapper_onnx_ms'):.1f} per_frame={pf('swapper_onnx_ms')/frames:.2f} "
        f"swapper_paste_total_ms={pf('swapper_paste_ms'):.1f} per_frame={pf('swapper_paste_ms')/frames:.2f} "
        f"swapper_seq_total_ms={pf('swapper_seq_ms'):.1f} per_frame={pf('swapper_seq_ms')/frames:.2f}",
        __name__
    )

