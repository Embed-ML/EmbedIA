import numpy as np
from embedia.wrappers.neural_net_base import DenseWrapperBase
from .base import DataWrapper


class DenseDataWrapper(DataWrapper, DenseWrapperBase):
    @property
    def weights(self):
        return self.target.weights

    @property
    def biases(self):
        # The existing C dense implementation requires a bias for every output.
        if self.target.biases is None:
            return np.zeros(self.output_shape[-1], dtype=np.float32)
        return self.target.biases

    @property
    def use_bias(self):
        return self.target.biases is not None
