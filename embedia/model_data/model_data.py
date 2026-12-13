"""Normalized sequential models. Shapes include the batch axis.

Generic block shapes may have any rank and unknown dimensions. Dense weights use
(input_features, output_features). Arrays are copied on construction.
These objects have no dependency on a source framework or code generator.
"""
from __future__ import annotations
from typing import Optional, Tuple
import numpy as np

Shape = Tuple[Optional[int], ...]


def validate_shape(shape: Shape) -> None:
    if not isinstance(shape, tuple):
        raise ValueError("Expected a shape tuple")
    for dim in shape:
        if dim is None:
            continue
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"Invalid dimension: {shape}")


class BlockData:
    name: str
    input_shape: Shape
    output_shape: Shape
    source_name: str | None = None

    def __init__(self, *, name, input_shape, output_shape, source_name=None):
        self.name = name
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.source_name = source_name
        self.__post_init__()

    def __post_init__(self):
        if not self.name:
            raise ValueError("Block name must not be empty")
        validate_shape(self.input_shape)
        validate_shape(self.output_shape)


class DenseData(BlockData):
    def __init__(self, *, weights, biases=None, **kwargs):
        self.weights = weights
        self.biases = biases
        super().__init__(**kwargs)

    weights: np.ndarray
    biases: np.ndarray | None = None

    def __post_init__(self):
        super().__post_init__()
        if len(self.input_shape) != 2 or len(self.output_shape) != 2:
            raise ValueError("Dense requires (batch, features) shapes")
        if self.input_shape[0] != self.output_shape[0]:
            raise ValueError("Dense must preserve the batch dimension")
        if self.input_shape[1] is None or self.output_shape[1] is None:
            raise ValueError("Dense requires known feature dimensions")
        self.weights = np.array(self.weights, copy=True)
        if self.weights.dtype != np.float32:
            raise ValueError("Dense weights must be float32; no implicit conversion")
        if self.weights.shape != (self.input_shape[1], self.output_shape[1]):
            raise ValueError("Dense weights do not match input/output shapes")
        if not np.isfinite(self.weights).all():
            raise ValueError("Dense weights must be finite")
        if self.biases is not None:
            self.biases = np.array(self.biases, copy=True)
            if self.biases.dtype != np.float32:
                raise ValueError("Dense biases must be float32")
            if self.biases.shape != (self.output_shape[1],):
                raise ValueError("Dense biases must contain one value per output")
            if not np.isfinite(self.biases).all():
                raise ValueError("Dense biases must be finite")


class ActivationData(BlockData):
    def __init__(self, *, function_name, **kwargs):
        self.function_name = function_name
        super().__init__(**kwargs)

    function_name: str

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.function_name, str) or not self.function_name.strip():
            raise ValueError("Activation requires a function name")
        if self.input_shape != self.output_shape:
            raise ValueError("Activation must preserve the shape")


class ModelData:
    name: str
    input_shape: Shape
    output_shape: Shape
    blocks: list[BlockData]
    source_format: str | None = None

    def __init__(self, *, name, input_shape, output_shape, blocks=None, source_format=None):
        self.name = name
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.blocks = [] if blocks is None else blocks
        self.source_format = source_format

    def validate(self) -> None:
        if not self.name or not self.blocks:
            raise ValueError("Model requires a name and at least one block")
        validate_shape(self.input_shape)
        validate_shape(self.output_shape)
        previous = self.input_shape
        names = set()
        for block in self.blocks:
            if block.name in names:
                raise ValueError(f"Duplicate block name: {block.name}")
            names.add(block.name)
            if block.input_shape != previous:
                raise ValueError(f"Disconnected shapes before {block.name}")
            previous = block.output_shape
        if previous != self.output_shape:
            raise ValueError("Final block does not match model output")
