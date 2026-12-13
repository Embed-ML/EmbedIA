from __future__ import annotations
"""Sequential float32 Gemm/Relu importer, independent of EmbedIA and onnx."""
from pathlib import Path
import numpy as np
from google.protobuf.message import DecodeError
from ._onnx_proto import ModelProto
from .model_importer import ModelImporter, ModelImportError
from embedia.model_data import ModelData, DenseData, ActivationData


class OnnxImporter(ModelImporter):
    """Accept a filesystem path or serialized ONNX bytes.

    Initial compatibility boundary: IR 7..10, default-domain opset 13,
    one sequential rank-2 input/output, constant embedded float32 weights,
    Gemm (transA=0) and Relu. Unsupported features fail explicitly.
    """

    def _import_model(self, source):
        payload = source if isinstance(source, bytes) else Path(source).read_bytes()
        proto = ModelProto()
        try:
            proto.ParseFromString(payload)
        except DecodeError as exc:
            raise ModelImportError("Invalid ONNX protobuf payload") from exc
        if not proto.HasField("graph") or not 7 <= proto.ir_version <= 10:
            raise ModelImportError("Expected an ONNX graph with IR version 7..10")
        if proto.functions or proto.training_info:
            raise ModelImportError("Local functions and training graphs are unsupported")
        if len(proto.opset_import) != 1 or proto.opset_import[0].domain != "" or proto.opset_import[0].version != 13:
            raise ModelImportError("Initial importer requires default-domain opset 13 only")
        graph = proto.graph
        if graph.sparse_initializer:
            raise ModelImportError("Sparse initializers are unsupported")
        if len(graph.input) != 1 or len(graph.output) != 1:
            raise ModelImportError("Exactly one graph input and one output are required")
        input_shape = self._shape(graph.input[0])
        declared_output = self._shape(graph.output[0])
        current = graph.input[0].name
        if not current or not graph.output[0].name:
            raise ModelImportError("Graph inputs/outputs require names")
        tensors = {}
        for tensor in graph.initializer:
            if not tensor.name or tensor.name in tensors or tensor.name == current:
                raise ModelImportError("Initializer names must be unique and distinct from graph input")
            tensors[tensor.name] = self._tensor(tensor)
        shape, blocks, names = input_shape, [], set()
        values = {current, *tensors}
        for node in graph.node:
            try:
                if node.domain or node.overload:
                    raise ValueError("Custom domains and overloads are unsupported")
                if not node.input or node.input[0] != current:
                    raise ValueError("Expected a sequential chain in topological order")
                if len(node.output) != 1 or not node.output[0] or node.output[0] in values:
                    raise ValueError("Expected one new, nonempty output name")
                name = self.unique_name(node.name, names, node.op_type.lower())
                if node.op_type == "Gemm":
                    weights, biases = self._gemm(node, tensors, shape)
                    out_shape = (shape[0], weights.shape[1])
                    block = DenseData(name=name, source_name=node.name or None,
                                      input_shape=shape, output_shape=out_shape,
                                      weights=weights, biases=biases)
                elif node.op_type == "Relu":
                    if len(node.input) != 1 or node.attribute:
                        raise ValueError("Relu requires one input and no attributes")
                    block = ActivationData(name=name, source_name=node.name or None,
                                           input_shape=shape, output_shape=shape,
                                           function_name="relu")
                else:
                    raise ValueError("Unsupported operation; supported: Gemm, Relu")
                blocks.append(block)
                shape = block.output_shape
                current = node.output[0]
                values.add(current)
            except (ValueError, KeyError) as exc:
                raise self.unsupported(node.op_type, node.name, str(exc)) from exc
        if current != graph.output[0].name:
            raise ModelImportError("Graph output must be the final operation output")
        # An unspecified output batch may be refined by the input batch.
        if declared_output[1] != shape[1] or (declared_output[0] is not None and declared_output[0] != shape[0]):
            raise ModelImportError("Declared graph output shape conflicts with inferred shape")
        return ModelData(name=graph.name or "onnx_model", input_shape=input_shape,
                         output_shape=shape, blocks=blocks, source_format="onnx")

    @staticmethod
    def _shape(value):
        tensor = value.type.tensor_type
        if tensor.elem_type != 1 or len(tensor.shape.dim) != 2:
            raise ModelImportError(f"{value.name}: expected rank-2 float32 tensor")
        shape = tuple(int(d.dim_value) if d.HasField("dim_value") else None for d in tensor.shape.dim)
        if shape[1] is None or any(d is not None and d <= 0 for d in shape):
            raise ModelImportError(f"{value.name}: only the batch dimension may be dynamic")
        return shape

    @staticmethod
    def _tensor(tensor):
        if tensor.data_type != 1:
            raise ModelImportError(f"{tensor.name}: only float32 initializers are supported")
        if tensor.data_location or tensor.external_data or tensor.HasField("segment"):
            raise ModelImportError(f"{tensor.name}: external/segmented tensors are unsupported")
        if any(d <= 0 for d in tensor.dims):
            raise ModelImportError(f"{tensor.name}: invalid tensor dimensions")
        if tensor.HasField("raw_data"):
            if tensor.float_data or len(tensor.raw_data) % 4:
                raise ModelImportError(f"{tensor.name}: invalid raw float32 data")
            data = np.frombuffer(tensor.raw_data, dtype="<f4").astype(np.float32, copy=True)
        else:
            data = np.asarray(tensor.float_data, dtype=np.float32)
        from math import prod
        if data.size != prod(tensor.dims):
            raise ModelImportError(f"{tensor.name}: tensor size does not match dimensions")
        return data.reshape(tuple(tensor.dims))

    @staticmethod
    def _gemm(node, tensors, shape):
        if len(node.input) not in (2, 3):
            raise ValueError("Gemm requires two or three inputs")
        attrs = {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 0}
        seen = set()
        for attr in node.attribute:
            if attr.name not in attrs or attr.name in seen or attr.ref_attr_name:
                raise ValueError(f"Unsupported or duplicate attribute: {attr.name}")
            seen.add(attr.name)
            field, kind = ("f", 1) if attr.name in ("alpha", "beta") else ("i", 2)
            if attr.type != kind or not attr.HasField(field):
                raise ValueError(f"Invalid attribute type: {attr.name}")
            attrs[attr.name] = getattr(attr, field)
        if attrs["transA"] != 0 or attrs["transB"] not in (0, 1):
            raise ValueError("Only transA=0 and transB in {0,1} are supported")
        if node.input[1] not in tensors:
            raise ValueError("Weights must be a constant initializer")
        weights = tensors[node.input[1]]
        if weights.ndim != 2:
            raise ValueError("Weights must have rank 2")
        if attrs["transB"]:
            weights = weights.T
        if weights.shape[0] != shape[1]:
            raise ValueError("Weights do not match input features")
        weights = weights * np.float32(attrs["alpha"])
        biases = None
        if len(node.input) == 3 and node.input[2]:
            if node.input[2] not in tensors:
                raise ValueError("Bias must be a constant initializer")
            bias = tensors[node.input[2]]
            n = weights.shape[1]
            if bias.shape not in ((), (1,), (n,), (1, 1), (1, n)):
                raise ValueError("Only scalar or per-output bias broadcasting is supported")
            biases = np.broadcast_to(bias.reshape(-1), (n,)).copy() * np.float32(attrs["beta"])
        return weights, biases
