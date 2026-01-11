# -*- coding: utf-8 -*-
"""
train.py

PELATIHAN MODEL ANN UNTUK PREDIKSI PNEUMONIA
---------------------------------------------
Bagian ini melatih model ANN menggunakan dataset X-ray paru-paru.
"""

# ✅ Install library KaggleHub untuk download dataset langsung dari Kaggle
# !pip install kagglehub

import kagglehub

# Download dataset
path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
print("Path to dataset files:", path)

# ============================================================
# 📚 Import library utama
# ============================================================
import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import Adam

# ============================================================
# 🔍 Tampilkan contoh dataset
# ============================================================
train_dir = os.path.join(path, "chest_xray/train")
val_dir = os.path.join(path, "chest_xray/val")
categories = ["NORMAL", "PNEUMONIA"]

plt.figure(figsize=(8, 4))
for i, category in enumerate(categories):
    img_folder = os.path.join(train_dir, category)
    img_name = os.listdir(img_folder)[0]
    img_path = os.path.join(img_folder, img_name)

    img = load_img(img_path, target_size=(150, 150))
    plt.subplot(1, 2, i + 1)
    plt.imshow(img, cmap='gray')
    plt.title(category)
    plt.axis("off")
plt.show()

# ============================================================
# 🧩 Load dan Preprocessing Dataset
# ============================================================
IMG_SIZE = 150

def load_data(directory):
    X, y = [], []
    for label, category in enumerate(categories):
        folder_path = os.path.join(directory, category)
        for img_name in os.listdir(folder_path)[:500]:
            img_path = os.path.join(folder_path, img_name)
            img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE), color_mode='grayscale')
            img = img_to_array(img) / 255.0
            X.append(img)
            y.append(label)
    return np.array(X), np.array(y)

X_train, y_train = load_data(train_dir)
X_val, y_val = load_data(val_dir)
X_test, y_test = load_data(os.path.join(path, "chest_xray/test"))

print("Train shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

# ============================================================
# 🧠 Arsitektur ANN
# ============================================================
model = Sequential([
    Flatten(input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================================
# 🎯 Training Model
# ============================================================
history = model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=32,
    validation_data=(X_val, y_val)
)

# Simpan model dan data test untuk digunakan di test.py
model.save("model_ann_pneumonia.h5")
np.savez("test_data.npz", X_test=X_test, y_test=y_test)
print("✅ Model dan data uji berhasil disimpan.")
