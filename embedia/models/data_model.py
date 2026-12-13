"""Generate EmbedIA layers from normalized model data."""
import re
from embedia.core.embedia_model import EmbediaModel
from embedia.model_data import DenseData, ActivationData


class DataModel(EmbediaModel):
    def _create_embedia_layers(self, options_array=None):
        self.model.validate()
        self._embedia_layers = []
        self._add_processing_layers(self.options.preprocessing)
        for block in self.model.blocks:
            if type(block) not in (DenseData, ActivationData):
                raise ValueError(f"Unsupported data block: {type(block).__name__}")
            if isinstance(block, ActivationData) and block.function_name != 'relu':
                raise ValueError(f"Unsupported data activation: {block.function_name}")
            self._embedia_layers.append(self._create_embedia_layer(block))
        self._add_processing_layers(self.options.postprocessing)
        self._complete_layers_shapes()
        return self._embedia_layers

    def get_unique_name(self, obj):
        # ONNX names can contain punctuation and need collision-safe C symbols.
        name = obj if isinstance(obj, str) else obj.wrapper.name
        name = re.sub(r'[^a-zA-Z0-9_]', '_', name)
        name = 'block_' + name
        candidate = name
        index = 2
        while candidate in self.names:
            candidate = f'{name}_{index}'
            index += 1
        self.names[candidate] = 1
        return candidate
