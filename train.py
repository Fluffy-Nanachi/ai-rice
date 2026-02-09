# -------------------------------------------------------------
#  Rice Leaf Disease Classification using DenseNet201 (CNN)
# -------------------------------------------------------------

import random
import pathlib
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

import sklearn.metrics as skm
from sklearn.utils.class_weight import compute_class_weight

# -------------------------------------------------------------
#  Reproducibility
# -------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# -------------------------------------------------------------
#  Data Augmentation Pipeline
# -------------------------------------------------------------
DATA_AUGMENTATION = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.2),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
    ],
    name="data_augmentation",
)

# -------------------------------------------------------------
#  Dataset Utilities
# -------------------------------------------------------------
def make_datasets(train_dir, val_dir, image_size=(80, 80), batch_size=32):
    """Load training and validation datasets from directory structure."""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
        seed=SEED,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="int",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_ds, val_ds, train_ds.class_names


def augment_and_preprocess(images, labels):
    images = tf.cast(images, tf.float32) / 255.0
    images = DATA_AUGMENTATION(images, training=True)
    return images, labels


def prepare_datasets(train_ds, val_ds, buffer_size=1000):
    train_ds = (
        train_ds.map(augment_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .cache()
        .shuffle(buffer_size, seed=SEED)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        val_ds.map(
            lambda x, y: (tf.cast(x, tf.float32) / 255.0, y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .prefetch(tf.data.AUTOTUNE)
    )

    counter = Counter()
    for _, labels in train_ds.unbatch():
        counter[int(labels.numpy())] += 1

    return train_ds, val_ds, counter


# -------------------------------------------------------------
#  Model Definition
# -------------------------------------------------------------
def build_model(image_size=(80, 80), n_classes=4):
    base_model = tf.keras.applications.DenseNet201(
        include_top=False,
        weights="imagenet",
        input_shape=(*image_size, 3),
        pooling="avg",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*image_size, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)

    return tf.keras.Model(inputs, outputs, name="RiceLeaf_DenseNet201")


# -------------------------------------------------------------
#  Class Weights
# -------------------------------------------------------------
def get_class_weights(counter):
    classes = np.array(sorted(counter.keys()))
    y = np.concatenate([[cls] * counter[cls] for cls in classes])
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return dict(zip(classes, weights))


# -------------------------------------------------------------
#  Custom Callback
# -------------------------------------------------------------
class PredictionDistributionCallback(tf.keras.callbacks.Callback):
    def __init__(self, val_ds, class_names, interval=10):
        super().__init__()
        self.val_ds = val_ds
        self.class_names = class_names
        self.interval = interval

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.interval == 0:
            preds = np.argmax(self.model.predict(self.val_ds, verbose=0), axis=1)
            counts = Counter(preds)
            print(
                f"\n[Epoch {epoch+1}] Prediction distribution:",
                {self.class_names[k]: v for k, v in counts.items()},
            )


# -------------------------------------------------------------
#  Training & Evaluation
# -------------------------------------------------------------
def plot_history(history):
    epochs = range(1, len(history.history["accuracy"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history.history["accuracy"], label="Train")
    plt.plot(epochs, history.history["val_accuracy"], label="Validation")
    plt.title("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history.history["loss"], label="Train")
    plt.plot(epochs, history.history["val_loss"], label="Validation")
    plt.title("Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def evaluate_model(model, val_ds, class_names):
    y_true, y_pred = [], []

    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))

    print("\nClassification Report")
    print(
        skm.classification_report(
            y_true, y_pred, target_names=class_names, digits=4
        )
    )

    cm = skm.confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.xticks(range(len(class_names)), class_names, rotation=45)
    plt.yticks(range(len(class_names)), class_names)
    plt.tight_layout()
    plt.show()


# -------------------------------------------------------------
#  Main Entry Point
# -------------------------------------------------------------
if __name__ == "__main__":

    BASE_DIR = pathlib.Path(__file__).parent.resolve()
    TRAIN_DIR = BASE_DIR / "RiceLeafs" / "train"
    VAL_DIR = BASE_DIR / "RiceLeafs" / "validation"

    print("Train path:", TRAIN_DIR)
    print("Validation path:", VAL_DIR)

    if not TRAIN_DIR.exists() or not VAL_DIR.exists():
        raise FileNotFoundError("Dataset folders not found.")

    train_raw, val_raw, class_names = make_datasets(
        TRAIN_DIR, VAL_DIR, image_size=(80, 80), batch_size=32
    )

    train_ds, val_ds, counter = prepare_datasets(train_raw, val_raw)

    class_weights = get_class_weights(counter)
    print("Class weights:", class_weights)

    model = build_model(image_size=(80, 80), n_classes=len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=8, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            "best_model.h5", monitor="val_accuracy", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6
        ),
        PredictionDistributionCallback(val_ds, class_names),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=40,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    plot_history(history)
    evaluate_model(model, val_ds, class_names)

    print("\nTraining complete. Best model saved as best_model.h5")
