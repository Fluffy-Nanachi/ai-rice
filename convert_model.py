import tensorflow as tf

IMAGE_SIZE = (80, 80)
NUM_CLASSES = 4

# --------------------------------------------------
# Rebuild the SAME model architecture
# --------------------------------------------------
base = tf.keras.applications.DenseNet201(
    include_top=False,
    weights=None,            # IMPORTANT
    input_shape=(*IMAGE_SIZE, 3),
    pooling="avg"
)
base.trainable = False

inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
x = base(inputs)
x = tf.keras.layers.Dropout(0.5)(x)
outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

# --------------------------------------------------
# Load weights from the original model
# --------------------------------------------------
model.load_weights("models/best_model.h5")

# --------------------------------------------------
# Save in legacy-compatible format
# --------------------------------------------------
model.save("models/best_model_compat.h5", save_format="h5")

print("✅ Model successfully converted to best_model_compat.h5")
