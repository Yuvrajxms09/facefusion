"""Rewrite static batch=1 face-swapper ONNX models (e.g. hyperswap_1c_256) to support dynamic batch."""
from __future__ import annotations

import hashlib
import os
import threading
import uuid
from pathlib import Path
from typing import Optional

_CONVERT_LOCK = threading.Lock()


def get_or_create_dynamic_batch_model(model_path: str, cache_dir: Optional[str] = None) -> str:
	"""Return path to a cached dynamic-batch ONNX copy of ``model_path``.

	Does not modify ``model_path`` in place. Patches:
	- All graph inputs and outputs: dim 0 -> ``'batch'``
	- All Reshape shape constants/initializers with dim 0 == 1 -> ``0`` (if -1 already present) else ``-1``
	- Re-runs ONNX shape inference and validates with ``onnx.checker.check_model``.
	"""
	src = Path(model_path)
	if not src.is_file():
		return model_path

	target_dir = Path(
		cache_dir
		or os.environ.get('FACEFUSION_DYNBATCH_ONNX_CACHE_PATH')
		or '.caches/dynbatch_models'
	)
	target_dir.mkdir(parents=True, exist_ok=True)

	with src.open('rb') as f:
		digest = hashlib.sha1(f.read()).hexdigest()[:12]
	dst = target_dir / f'{src.stem}_dynbatch_{digest}.onnx'

	if dst.is_file() and dst.stat().st_size > 0:
		return str(dst)

	with _CONVERT_LOCK:
		if dst.is_file() and dst.stat().st_size > 0:
			return str(dst)

		import onnx
		from onnx import numpy_helper

		model = onnx.load(str(src))

		for tensor in list(model.graph.input) + list(model.graph.output):
			if tensor.type.tensor_type.shape.dim:
				d0 = tensor.type.tensor_type.shape.dim[0]
				d0.ClearField('dim_value')
				d0.dim_param = 'batch'

		init_map = {t.name: t for t in model.graph.initializer}
		const_map = {}
		for node in model.graph.node:
			if node.op_type == 'Constant':
				for attr in node.attribute:
					if attr.name == 'value':
						const_map[node.output[0]] = attr

		for node in model.graph.node:
			if node.op_type != 'Reshape' or len(node.input) < 2:
				continue
			shape_name = node.input[1]
			if shape_name in const_map:
				attr = const_map[shape_name]
				arr = numpy_helper.to_array(attr.t).copy()
				if arr.ndim == 1 and len(arr) >= 2 and arr[0] == 1:
					arr[0] = 0 if (-1 in arr) else -1
					attr.t.CopyFrom(numpy_helper.from_array(arr, name=attr.t.name))
			elif shape_name in init_map:
				arr = numpy_helper.to_array(init_map[shape_name]).copy()
				if arr.ndim == 1 and len(arr) >= 2 and arr[0] == 1:
					arr[0] = 0 if (-1 in arr) else -1
					init_map[shape_name].CopyFrom(numpy_helper.from_array(arr, name=shape_name))

		del model.graph.value_info[:]
		model = onnx.shape_inference.infer_shapes(model)
		onnx.checker.check_model(model)

		tmp = dst.with_suffix(f'.tmp.{uuid.uuid4().hex[:8]}.onnx')
		onnx.save(model, str(tmp))
		tmp.replace(dst)
		return str(dst)
