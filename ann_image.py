# -*- coding: utf-8 -*-
"""
ANN-IMAGE.py

PREDIKSI PNEUMONIA MENGGUNAKAN ARTIFICIAL NEURAL NETWORK (ANN)
---------------------------------------------------------------
Model ANN digunakan untuk mengklasifikasikan citra X-ray paru-paru menjadi
dua kelas: NORMAL dan PNEUMONIA.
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

'''
Penjelasan singkat:
os → mengelola direktori dan file dataset
numpy → manipulasi data numerik
matplotlib → visualisasi gambar/grafik
load_img & img_to_array → konversi gambar ke array numerik
Sequential, Dense, Flatten → membangun model ANN
Adam → optimizer
'''

# ============================================================
# 🔍 Tampilkan contoh dataset
# ============================================================
train_dir = os.path.join(path, "chest_xray/train")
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
        for img_name in os.listdir(folder_path)[:500]:  # dibatasi agar cepat
            img_path = os.path.join(folder_path, img_name)
            img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE), color_mode='grayscale')
            img = img_to_array(img) / 255.0  # normalisasi
            X.append(img)
            y.append(label)
    return np.array(X), np.array(y)

X_train, y_train = load_data(os.path.join(path, "chest_xray/train"))
X_test, y_test = load_data(os.path.join(path, "chest_xray/test"))

print("Train shape:", X_train.shape)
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
    validation_split=0.2
)

# ============================================================
# 📊 Evaluasi Model
# ============================================================
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

# ============================================================
# 📈 Visualisasi Akurasi dan Loss
# ============================================================
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Loss')
plt.legend()

plt.show()

# ============================================================
# 🩻 Contoh Prediksi Satu Gambar
# ============================================================
img = load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE), color_mode='grayscale')
img = img_to_array(img) / 255.0
img = np.expand_dims(img, axis=0)

prediction = model.predict(img)
print("Prediction:", "PNEUMONIA" if prediction > 0.5 else "NORMAL")
