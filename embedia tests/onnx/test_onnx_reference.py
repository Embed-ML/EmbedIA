"""Optional integration test using official ONNX tools, never runtime dependencies."""
import importlib.util
import unittest
import numpy as np
from embedia.model_data import DenseData
from embedia.model_import import OnnxImporter

HAS_REFERENCE = all(importlib.util.find_spec(p) is not None for p in ("onnx", "onnxruntime"))


@unittest.skipUnless(HAS_REFERENCE, "Optional onnx/onnxruntime packages unavailable")
class ReferenceTests(unittest.TestCase):
    def test_official_model_and_runtime(self):
        import onnx
        import onnxruntime as ort
        from onnx import helper, numpy_helper, TensorProto

        rng = np.random.default_rng(42)
        w = rng.normal(size=(4, 3)).astype(np.float32)
        b = rng.normal(size=4).astype(np.float32)
        w2 = rng.normal(size=(4, 2)).astype(np.float32)
        graph = helper.make_graph(
            [helper.make_node("Gemm", ["x", "w", "b"], ["h"],
                              transB=1, alpha=0.5, beta=2.0),
             helper.make_node("Relu", ["h"], ["r"]),
             helper.make_node("Gemm", ["r", "w2"], ["y"])],
            "official_reference",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 3])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 2])],
            initializer=[numpy_helper.from_array(a, name) for name, a in
                         [("w", w), ("b", b), ("w2", w2)]])
        source = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        source.ir_version = 8
        onnx.checker.check_model(source)
        payload = source.SerializeToString()
        model = OnnxImporter().import_model(payload)
        x = rng.normal(size=(16, 3)).astype(np.float32)
        expected = ort.InferenceSession(payload, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        actual = x.copy()
        for block in model.blocks:
            if isinstance(block, DenseData):
                actual = actual @ block.weights
                if block.biases is not None:
                    actual += block.biases
            else:
                actual = np.maximum(actual, 0)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
