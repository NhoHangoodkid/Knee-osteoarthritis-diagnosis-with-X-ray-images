"""Shared helpers for exporting and validating PyTorch models as ONNX."""

import json

import numpy as np
import onnx
import onnxruntime as ort
import torch


def verify_torch_export(model, inputs, input_names, output_name, output_path, metadata = None):
    """Export a static two-image ONNX graph and compare it with PyTorch outputs."""
    model.eval().cpu()
    with torch.inference_mode():
        expected = model(*inputs).cpu().numpy()

    torch.onnx.export(
        model,
        inputs,
        str(output_path),
        input_names=input_names,
        output_names=[output_name],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    onnx_model = onnx.load(str(output_path))
    if metadata:
        # Runtime inference reads this metadata to recover model-specific preprocessing.
        for key, value in metadata.items():
            item = onnx_model.metadata_props.add()
            item.key = key
            item.value = json.dumps(value)
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(output_path))

    session = ort.InferenceSession(
        str(output_path),
        providers=["CPUExecutionProvider"],
    )
    actual_output = session.run(
        [output_name],
        {
            name: tensor.cpu().numpy()
            for name, tensor in zip(input_names, inputs)
        },
    )[0]
    if not isinstance(actual_output, np.ndarray):
        raise TypeError("ONNX verification expected a dense tensor output.")
    # Reject exports whose predictions drift beyond the established tolerance.
    np.testing.assert_allclose(actual_output, expected, rtol=1e-3, atol=1e-4)
    print(f"Exported and numerically verified: {output_path}")
