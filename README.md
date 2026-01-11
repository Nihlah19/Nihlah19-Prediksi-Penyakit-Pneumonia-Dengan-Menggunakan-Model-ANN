# 🧠 Prediksi Pneumonia Menggunakan Artificial Neural Network (ANN)

Proyek ini bertujuan untuk **memprediksi kondisi paru-paru (NORMAL / PNEUMONIA)** dari citra X-ray menggunakan model **Artificial Neural Network (ANN)**.

---

## 📋 Deskripsi Singkat

Artificial Neural Network (ANN) adalah model komputasi yang meniru cara kerja jaringan saraf manusia. ANN terdiri dari neuron-neuron yang terhubung dalam beberapa lapisan — input, hidden, dan output — yang memproses data untuk melakukan prediksi.

Pada proyek ini:

- Citra X-ray diubah menjadi data numerik.
- Data diflatten menjadi vektor.
- ANN digunakan untuk klasifikasi dua kelas: **NORMAL** dan **PNEUMONIA**.

---

## 🧾 Dataset

**Nama:** Chest X-Ray Pneumonia  
**Sumber:** [Kaggle – Paul Timothy Mooney](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)  
**Jenis Data:** Citra medis (X-ray paru-paru)  
**Jumlah Kelas:**

- NORMAL
- PNEUMONIA

**Struktur Dataset:**

- `train/` → data latih
- `test/` → data uji
- `val/` → data validasi

Dataset diunduh otomatis menggunakan **KaggleHub**, sehingga kamu tidak perlu API Key atau unduh manual.

---

## 🎯 Tujuan Penelitian

1. Membangun model ANN untuk klasifikasi citra X-ray paru-paru.
2. Memprediksi kondisi NORMAL atau PNEUMONIA.
3. Mengevaluasi performa model berdasarkan akurasi dan loss.
4. Menganalisis kemampuan ANN dalam mengenali pola citra medis.

---

## ⚙️ Persiapan Lingkungan

### 🧩 1️⃣ Clone Repository

````bash
git clone https://github.com/Nihlah19/Nihlah19-Prediksi-Penyakit-Pneumonia-Dengan-Menggunakan-Model-ANN.git
cd PREDIKSI PNEUMONIA ANN

## 🧰 2️⃣ Install Dependensi

Pastikan kamu sudah menginstal **Python ≥ 3.9**.
Kemudian jalankan perintah berikut untuk menginstal seluruh dependensi:

```bash
pip install -r requirements.txt
````

### Dependensi utama:

- **tensorflow** → membangun dan melatih model ANN
- **numpy** → pemrosesan numerik
- **matplotlib** → visualisasi hasil
- **kagglehub** → mengunduh dataset langsung dari Kaggle

---

## 📦 3️⃣ Login ke KaggleHub

Agar dataset dapat diunduh otomatis dari Kaggle tanpa perlu API key manual, jalankan:

```bash
pip install kagglehub
kagglehub login
```

Setelah login di browser, token autentikasi akan disimpan otomatis dan dapat digunakan oleh script.

---

## 🚀 Tata Cara Menjalankan Proyek

### 🔹 1️⃣ Jalankan Script Model

Untuk menjalankan pelatihan dan evaluasi model ANN:

```bash
python ANN-IMAGE.py
```

Proses ini akan:

- Mengunduh dataset dari Kaggle
- Melakukan preprocessing citra
- Melatih model ANN selama **15 epoch**
- Menampilkan grafik akurasi dan loss
- Melakukan evaluasi pada data uji

---

### 🔹 2️⃣ Visualisasi Hasil

Script akan menampilkan dua grafik utama:

1. **Accuracy vs Validation Accuracy**
2. **Loss vs Validation Loss**

Visualisasi ini membantu memantau performa model dan mendeteksi kemungkinan **overfitting**.

---

### 🔹 3️⃣ Melakukan Prediksi Manual

Di bagian akhir script, terdapat contoh prediksi 1 gambar uji:

```python
img = load_img(img_path, target_size=(150, 150), color_mode='grayscale')
prediction = model.predict(img)
```

**Output:**

```
Prediction: NORMAL
```

atau

```
Prediction: PNEUMONIA
```

---

## 📊 Hasil Pelatihan Model

| Metrik                | Nilai             |
| --------------------- | ----------------- |
| **Akurasi Training**  | ≈ 100%            |
| **Akurasi Validasi**  | 93%–98%           |
| **Akurasi Tertinggi** | 98% (epoch ke-14) |
| **Loss Training**     | < 0.01            |
| **Loss Validasi**     | Stabil dan rendah |

---

## 📈 Interpretasi

Model menunjukkan performa tinggi dengan kemampuan generalisasi yang baik.  
Terdapat sedikit indikasi **overfitting**, tetapi akurasi validasi tetap stabil dan tinggi.

---

## 🧩 Analisis

- ANN mampu belajar cepat dari data citra X-ray.
- Overfitting ringan dapat diatasi dengan menambahkan **dropout** atau **data augmentation**.
- Meskipun **CNN** lebih direkomendasikan untuk data citra, ANN cukup kuat sebagai **baseline model**.
- ANN cocok digunakan sebagai langkah awal sebelum menggunakan model yang lebih kompleks seperti CNN.

---

## ✅ Kesimpulan

- ANN berhasil mengklasifikasikan citra X-ray paru-paru menjadi **NORMAL** dan **PNEUMONIA** dengan akurasi hingga **98%**.
- ANN efektif digunakan sebagai **model dasar (baseline)** sebelum beralih ke CNN.
- Dapat dijadikan sistem pendukung diagnosis penyakit paru-paru berbasis citra medis.

---

## 🔮 Rekomendasi Pengembangan

- Gunakan **Convolutional Neural Network (CNN)** untuk performa lebih tinggi.
- Terapkan **data augmentation** untuk meningkatkan generalisasi.
- Tambahkan **dropout layer** untuk mengurangi overfitting.
- Gunakan **transfer learning** dengan model pretrained seperti **VGG16** atau **ResNet50**.

---

## 📜 Lisensi

Proyek ini dilisensikan di bawah **MIT License** — bebas digunakan, dimodifikasi, dan dikembangkan untuk tujuan pembelajaran maupun penelitian.

---

## 👩‍💻 Dibuat oleh

**Nihlah Auliya**  
📅 **Tahun:** 2026  
🎓 **Proyek:** _Prediksi Pneumonia Menggunakan Artificial Neural Network (ANN)_
