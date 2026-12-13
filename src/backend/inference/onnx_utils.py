"""Shared ONNX Runtime provider selection and optimized session creation."""

import onnxruntime as ort


def available_onnx_providers():
    """Prefer CUDA execution when the installed ONNX Runtime build supports it."""
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "CPUExecutionProvider" not in available:
        raise RuntimeError(f"No supported ONNX Runtime provider is installed: {available}")
    return ["CPUExecutionProvider"]


def create_onnx_session(model_path, intra_op_threads, providers):
    """Create an optimized ONNX session with bounded CPU thread usage."""
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Sequential graph execution and a configured thread limit avoid CPU oversubscription.
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = intra_op_threads
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=providers,
    )
