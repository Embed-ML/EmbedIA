from embedia.wrappers.neural_net_base import ActivationWrapperBase
from .base import DataWrapper


class ActivationDataWrapper(DataWrapper, ActivationWrapperBase):
    @property
    def function_name(self):
        return self.target.function_name
