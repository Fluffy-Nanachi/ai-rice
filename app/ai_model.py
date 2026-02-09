import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

MODEL = Path(__file__).parent.parent / "models" / "best_model_compat.h5"
CLASSES = ["BrownSpot", "Healthy", "Hispa", "LeafBlast"]

model = tf.keras.models.load_model(MODEL, compile=False)

def predict_from_array(frame):
    img = Image.fromarray(frame).resize((80, 80))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, 0)
    p = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(p))
    return CLASSES[idx], float(p[idx])
