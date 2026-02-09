import tensorflow as tf
from pathlib import Path

# Paths
MODEL_DIR = Path("models")
H5_MODEL = MODEL_DIR / "best_model_compat.h5"
TFLITE_MODEL = MODEL_DIR / "best_model.tflite"

# Load trained model
model = tf.keras.models.load_model(H5_MODEL, compile=False)

# Create converter
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Optimization (IMPORTANT for Raspberry Pi)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Convert
tflite_model = converter.convert()

# Save
TFLITE_MODEL.write_bytes(tflite_model)

print("✅ Conversion complete!")
print(f"Saved to: {TFLITE_MODEL}")
