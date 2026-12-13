# Iris assets / Recursos Iris

- `iris.onnx` — trained 4 → Dense(8) → ReLU → Dense(3) network / red entrenada.
- `normalization.npz` — `mean`, `scale`, fitted on 105 training samples / ajustados con 105 muestras de entrenamiento.
- `test_data.npz` — normalized `x` (45 × 4), labels `y`, original Iris `indices` / entradas normalizadas, etiquetas e índices originales.
- `reference_outputs.npz` — `tensorflow`, scores from the original trained model / puntuaciones del modelo entrenado original.
- `dense_relu.onnx` — small deterministic importer fixture / modelo pequeño de parámetros fijos para probar el importador.

Feature order / Orden de medidas (cm)

1. Sepal length / Largo del sépalo
2. Sepal width / Ancho del sépalo
3. Petal length / Largo del pétalo
4. Petal width / Ancho del pétalo

Classes / Clases — 0 setosa, 1 versicolor, 2 virginica.

Normalize raw measurements with `(x - mean) / scale`, then convert to float32. Test inputs are already normalized.
Normalizar las medidas con `(x - mean) / scale` y convertir a float32. Las entradas de prueba ya están normalizadas.

Origin / Origen — Iris from sklearn, stratified 105/45 split with random_state=42. Model trained with TensorFlow; exported with a Dense/ReLU-specific ONNX exporter. Original experiment used TensorFlow 2.20.0, ONNX Runtime 1.20.1 and NumPy 2.2.6. Accuracy / Exactitud 41/45.
