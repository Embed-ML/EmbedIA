"""Private protobuf descriptor for a deliberately limited ONNX subset.

Wire field numbers follow the ONNX schema (Apache-2.0):
https://github.com/onnx/onnx/blob/v1.17.0/onnx/onnx.proto
This is not the ONNX validator or a complete schema. Omitted metadata is
preserved by protobuf as unknown fields; supported semantics are checked by
the importer. No onnx package, protoc executable or native ONNX runtime needed.
"""
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


def _build():
    file = descriptor_pb2.FileDescriptorProto(
        name="embedia_import_subset.proto", package="import_subset", syntax="proto2")
    # Scalar types use protobuf FieldDescriptorProto constants.
    I64, I32, FLOAT, STR, BYTES, MSG = 3, 5, 2, 9, 12, 11

    def message(name, fields):
        msg = file.message_type.add(name=name)
        for field_name, number, kind, repeated in fields:
            f = msg.field.add(name=field_name, number=number,
                              label=3 if repeated else 1,
                              type=MSG if isinstance(kind, str) else kind)
            if isinstance(kind, str):
                f.type_name = f".import_subset.{kind}"

    message("Dimension", [("dim_value", 1, I64, False), ("dim_param", 2, STR, False)])
    message("Shape", [("dim", 1, "Dimension", True)])
    message("TensorType", [("elem_type", 1, I32, False), ("shape", 2, "Shape", False)])
    message("Type", [("tensor_type", 1, "TensorType", False)])
    message("Value", [("name", 1, STR, False), ("type", 2, "Type", False)])
    message("Entry", [("key", 1, STR, False), ("value", 2, STR, False)])
    message("Tensor", [("dims", 1, I64, True), ("data_type", 2, I32, False),
                       ("segment", 3, BYTES, False),
                       ("float_data", 4, FLOAT, True), ("name", 8, STR, False),
                       ("raw_data", 9, BYTES, False),
                       ("external_data", 13, "Entry", True),
                       ("data_location", 14, I32, False)])
    message("Attribute", [("name", 1, STR, False), ("f", 2, FLOAT, False),
                          ("i", 3, I64, False), ("type", 20, I32, False),
                          ("ref_attr_name", 21, STR, False)])
    message("Node", [("input", 1, STR, True), ("output", 2, STR, True),
                     ("name", 3, STR, False), ("op_type", 4, STR, False),
                     ("attribute", 5, "Attribute", True), ("domain", 7, STR, False),
                     ("overload", 8, STR, False)])
    message("Graph", [("node", 1, "Node", True), ("name", 2, STR, False),
                      ("initializer", 5, "Tensor", True),
                      ("input", 11, "Value", True), ("output", 12, "Value", True),
                      ("sparse_initializer", 15, BYTES, True)])
    message("Opset", [("domain", 1, STR, False), ("version", 2, I64, False)])
    message("Model", [("ir_version", 1, I64, False), ("graph", 7, "Graph", False),
                      ("opset_import", 8, "Opset", True),
                      ("training_info", 20, BYTES, True), ("functions", 25, BYTES, True)])
    pool = descriptor_pool.DescriptorPool()
    pool.Add(file)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("import_subset.Model"))


ModelProto = _build()
