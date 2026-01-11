# -*- coding: utf-8 -*-
"""
test.py

EVALUASI DAN PREDIKSI MENGGUNAKAN MODEL ANN
--------------------------------------------
Bagian ini memuat model yang telah dilatih dan melakukan
evaluasi serta prediksi pada data baru.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import load_model

# ============================================================
# 📊 Evaluasi Model
# ============================================================
data = np.load("test_data.npz")
X_test, y_test = data["X_test"], data["y_test"]

model = load_model("model_ann_pneumonia.h5")

loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

# ============================================================
# 🩻 Contoh Prediksi Satu Gambar
# ============================================================
IMG_SIZE = 150
path = "."

img_folder = os.path.join(path, "chest_xray/test/PNEUMONIA")
img_name = os.listdir(img_folder)[0]
img_path = os.path.join(img_folder, img_name)

img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE), color_mode='grayscale')
img = img_to_array(img) / 255.0
img = np.expand_dims(img, axis=0)

prediction = model.predict(img)
print("Prediction:", "PNEUMONIA" if prediction > 0.5 else "NORMAL")
    