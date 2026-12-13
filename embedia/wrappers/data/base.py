"""Adapters for normalized block descriptions."""
from embedia.wrappers.neural_net_base import NeuralNetWrapperBase


class DataWrapper(NeuralNetWrapperBase):
    @property
    def name(self):
        return self.target.name

    @property
    def input_shape(self):
        return self.target.input_shape

    @property
    def output_shape(self):
        return self.target.output_shape
