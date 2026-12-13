"""Independent wire fixtures: do not serialize with the reader's descriptor."""
import struct
import tempfile
import unittest
from pathlib import Path
import numpy as np
from embedia.model_data import DenseData
from embedia.model_import import OnnxImporter, ModelImportError


def varint(value):
    result = bytearray()
    while value > 127:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def integer(field, value):
    return varint(field << 3) + varint(value)


def blob(field, value):
    if isinstance(value, str):
        value = value.encode()
    return varint((field << 3) | 2) + varint(len(value)) + value


def value_info(name, features):
    dims = blob(1, blob(2, "batch")) + blob(1, integer(1, features))
    return blob(1, name) + blob(2, blob(1, integer(1, 1) + blob(2, dims)))


def tensor(name, array, raw=True, external=False):
    array = np.asarray(array, dtype=np.float32)
    result = b"".join(integer(1, d) for d in array.shape) + integer(2, 1) + blob(8, name)
    data = array.astype("<f4").tobytes()
    result += blob(9 if raw else 4, data)
    return result + (integer(14, 1) if external else b"")


def attribute(name, value):
    if isinstance(value, float):
        return blob(1, name) + varint((2 << 3) | 5) + struct.pack("<f", value) + integer(20, 1)
    return blob(1, name) + integer(3, value) + integer(20, 2)


def node(op, inputs, output, attrs=(), name=""):
    return (b"".join(blob(1, x) for x in inputs) + blob(2, output) + blob(3, name)
            + blob(4, op) + b"".join(blob(5, attribute(k, v)) for k, v in attrs))


def fixture(*, transposed=False, raw=True, bias=True, alpha=1.0, beta=1.0,
            operation="Relu", external=False, branching=False, opset=13,
            output_features=1):
    w = np.array([[1, -2, 3], [4, 5, -6]], dtype=np.float32)
    b = np.array([0.5, -1, 2], dtype=np.float32)
    w2 = np.array([[2], [-3], [0.25]], dtype=np.float32)
    nodes = [node("Gemm", ["x", "w"] + (["b"] if bias else []), "h",
                  [("transB", int(transposed)), ("alpha", alpha), ("beta", beta)], "same"),
             node(operation, ["x" if branching else "h"], "r", name="same"),
             node("Gemm", ["r", "w2"], "y")]
    graph = b"".join(blob(1, n) for n in nodes) + blob(2, "example")
    for name, array in [("w", w.T if transposed else w), ("w2", w2)] + ([("b", b)] if bias else []):
        graph += blob(5, tensor(name, array, raw=raw, external=external))
    graph += blob(11, value_info("x", 2)) + blob(12, value_info("y", output_features))
    payload = integer(1, 8) + blob(7, graph) + blob(8, integer(2, opset))
    return payload, w, b, w2


class ImportTests(unittest.TestCase):
    def test_numeric_equivalence_and_names(self):
        for raw in (True, False):
            for transposed in (True, False):
                with self.subTest(raw=raw, transposed=transposed):
                    payload, w, b, w2 = fixture(raw=raw, transposed=transposed, alpha=2.0, beta=0.5)
                    model = OnnxImporter().import_model(payload)
                    x = np.array([[1, -2], [-3, 4], [0, 0]], dtype=np.float32)
                    expected = np.maximum(2 * (x @ w) + 0.5 * b, 0) @ w2
                    actual = x
                    for block in model.blocks:
                        if isinstance(block, DenseData):
                            actual = actual @ block.weights
                            if block.biases is not None:
                                actual += block.biases
                        else:
                            actual = np.maximum(actual, 0)
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
                    self.assertEqual([l.name for l in model.blocks], ["same", "same_2", "gemm"])
                    self.assertEqual(model.output_shape, (None, 1))

    def test_path_and_optional_bias(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "network.onnx"
            path.write_bytes(fixture(bias=False)[0])
            model = OnnxImporter().import_model(path)
            self.assertIsNone(model.blocks[0].biases)

    def test_rejections(self):
        cases = [dict(operation="Sigmoid"), dict(external=True), dict(branching=True),
                 dict(opset=12), dict(output_features=2)]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ModelImportError):
                OnnxImporter().import_model(fixture(**case)[0])

    def test_invalid_payload(self):
        for data in (b"", b"not an onnx model", b"\xff"):
            with self.subTest(data=data), self.assertRaises(ModelImportError):
                OnnxImporter().import_model(data)

    def test_data_validation_and_array_ownership(self):
        weights = np.ones((2, 3), dtype=np.float32)
        block = DenseData(name="dense", input_shape=(None, 2), output_shape=(None, 3), weights=weights)
        weights[:] = 0
        self.assertTrue(block.weights.all())
        with self.assertRaises(ValueError):
            DenseData(name="dense", input_shape=(None, 2), output_shape=(None, 3), weights=weights.astype(np.float64))
        with self.assertRaises(ValueError):
            DenseData(name="dense", input_shape=(None, 2), output_shape=(None, 3), weights=weights, biases=np.ones(2, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
