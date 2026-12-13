"""The shared data contract must not inherit ONNX-specific restrictions."""
import unittest
from embedia.model_data import ModelData, BlockData, ActivationData


class ModelDataTests(unittest.TestCase):
    def test_classifier_can_return_one_label_per_sample(self):
        block = BlockData(name="classifier", input_shape=(None, 4), output_shape=(None,))
        model = ModelData(name="classifier", input_shape=(None, 4),
                          output_shape=(None,), blocks=[block])
        model.validate()

    def test_generic_shapes_and_activation(self):
        block = ActivationData(name="activation", input_shape=(None, 8, 8, 3),
                               output_shape=(None, 8, 8, 3), function_name="tanh")
        self.assertEqual(block.function_name, "tanh")

    def test_disconnected_blocks_are_rejected(self):
        model = ModelData(name="invalid", input_shape=(None, 4), output_shape=(None,),
                          blocks=[BlockData(name="classifier", input_shape=(None, 3), output_shape=(None,))])
        with self.assertRaises(ValueError):
            model.validate()


if __name__ == "__main__":
    unittest.main()
