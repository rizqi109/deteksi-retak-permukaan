# Sistem Identifikasi dan Pemetaan Retak Permukaan

Aplikasi untuk mengenali retak permukaan dari foto menggunakan **Instance Segmentation YOLO**, memperkirakan luasnya, menentukan prioritas, dan menampilkan lokasinya di peta berdasarkan data GPS pada foto.

## Deskripsi Proyek

Retak pada permukaan, seperti jalan dan tembok, perlu dikenali dan didokumentasikan agar kondisinya dapat dipantau. Proyek ini memanfaatkan computer vision untuk mendeteksi area retak, lalu menghitung luasnya sebagai persentase area foto.

Jika foto menyimpan metadata GPS, hasil identifikasi dikaitkan dengan lintang dan bujur sehingga titik retak dapat ditampilkan pada peta.

## Tujuan

1. Mengidentifikasi retak permukaan menggunakan Instance Segmentation YOLO.
2. Memperkirakan luas retak dan menentukan prioritasnya.
3. Membaca metadata GPS yang tersimpan pada foto.
4. Menampilkan lokasi retak pada peta digital.
5. Membantu dokumentasi dan pemetaan kondisi permukaan.

## Fitur Sistem

- **Identifikasi retak:** menandai area retak pada foto dengan mask. Beberapa foto dapat diunggah sekaligus.
- **Estimasi luas dan prioritas:** menghitung persentase area retak, lalu mengelompokkannya menjadi rendah, sedang, atau tinggi.
- **Pembacaan GPS:** mengambil lintang, bujur, dan waktu pengambilan foto dari metadata EXIF.
- **Peta lokasi:** menampilkan titik retak dengan warna hijau (rendah), kuning (sedang), atau merah (tinggi).
- **Mode Bandingkan:** menampilkan hasil kotak deteksi dan mask segmentasi secara berdampingan.

## Alur Kerja Sistem

Foto → Segmentasi YOLO → Luas retak → Prioritas → GPS → Peta

## Tangkapan Layar

### Analisis foto
![Analisis foto 1](<docs/analisis(1).jpeg>)
![Analisis foto 2](<docs/analisis(2).jpeg>)

### Peta lokasi retak
![Peta lokasi retak](docs/peta.jpeg)

### Mode Bandingkan
![Mode Bandingkan 1](<docs/bandingkan(1).jpeg>)
![Mode Bandingkan 2](<docs/bandingkan(2).jpeg>)


## Instalasi

Pastikan Python (diuji dengan 3.13) dan Git sudah terpasang.

```bash
git clone https://github.com/rizqi109/deteksi-retak-jalan.git
cd deteksi-retak-jalan
python -m venv .venv
.venv\Scripts\activate
```

Laptop dengan GPU NVIDIA: pasang PyTorch versi CUDA terlebih dahulu (lihat [panduan PyTorch](https://pytorch.org/get-started/locally/)). Contoh yang dipakai tim:

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

Lalu pasang dependensi. Laptop tanpa GPU NVIDIA cukup menjalankan perintah ini saja.

```bash
pip install -r requirements.txt
```

## Cara Menjalankan

```bash
streamlit run app.py
```

Buka alamat yang muncul di terminal, unggah foto JPG atau PNG, lalu pilih mode **Analisis dan peta** atau **Bandingkan deteksi vs segmentasi**.

Foto di folder `samples/` sudah dihapus metadata GPS-nya, sehingga tidak muncul di peta. Untuk mencoba peta, gunakan foto asli yang menyimpan GPS.

## Dataset

[Crack-seg](https://docs.ultralytics.com/datasets/segment/crack-seg/) dari Ultralytics berisi foto retak pada jalan dan tembok dengan label polygon, 1 kelas (crack). Sumber aslinya adalah dataset "crack" di Roboflow Universe (2022).

| Bagian | Jumlah gambar |
|---|---|
| Train | 3.717 |
| Validasi | 200 |
| Test | 112 |
| Total | 4.029 |

Dataset terunduh otomatis lewat `crack-seg.yaml` bawaan Ultralytics. Label polygon yang sama dipakai untuk kedua model. Pada model deteksi, polygon otomatis diubah menjadi bounding box.

## Metode

Dua model di-fine-tune dari bobot pretrained YOLO26n (Ultralytics) pada dataset yang sama.

| | Model deteksi | Model segmentasi |
|---|---|---|
| Bobot awal | `yolo26n.pt` | `yolo26n-seg.pt` |
| Hasil training | `best_det.pt` | `best_seg.pt` |
| Keluaran | Bounding box | Bounding box dan mask |

Pengaturan training sama untuk keduanya: maksimal 100 epoch, early stopping `patience=20`, `imgsz=640`, `batch=16`, `seed=0`, optimizer auto (AdamW), GPU Tesla T4 di Kaggle. Kode lengkap ada di folder `notebooks/`.

Cara evaluasi:

- mAP box dan mask diukur pada 112 gambar test.
- Kecepatan diukur pada test set dengan `batch=1` di GPU Tesla T4. Waktu total mencakup preprocess, inferensi, dan postprocess.
- Error luas adalah selisih luas retak (% area foto) antara prediksi dan label asli, dengan `conf=0,25`. Untuk model deteksi, luas dihitung dari area bounding box.

## Hasil

### Perbandingan model (test set, Tesla T4)

| Metrik | Deteksi | Segmentasi |
|---|---|---|
| Box mAP50 | 0,741 | 0,732 |
| Box mAP50-95 | 0,563 | 0,541 |
| Mask mAP50 | - | 0,621 |
| Mask mAP50-95 | - | 0,233 |
| Waktu inferensi per foto | 12,3 ms | 15,9 ms |
| Waktu total per foto | 14,6 ms | 19,0 ms |
| FPS | 68,7 | 52,6 |
| Waktu per foto di CPU laptop demo ([Ryzen 5 5500u]) | 63,3 ms (15,8 FPS) | 85,3 ms (11,7 FPS) |
| Rata-rata error luas (poin persen) | 20,29 | 0,69 |

- Kemampuan menemukan retak hampir sama (selisih box mAP50 hanya 0,009).
- Model deteksi lebih cepat, tetapi segmentasi tetap real-time pada GPU ini.
- Luas dari bounding box totalnya sekitar 11 kali luas asli karena latar di dalam kotak ikut terhitung. Luas dari mask lebih dekat ke luas asli pada 110 dari 112 gambar.
- Model segmentasi dipilih untuk aplikasi karena sistem membutuhkan estimasi luas.

### Estimasi luas (model segmentasi)

Luas retak asli di test set sekitar 0,4% sampai 5,8% dari foto (rata-rata 1,98%). Rata-rata error 0,69 poin persen terlihat kecil, tetapi median error relatifnya sekitar 28%, sehingga estimasi ini merupakan perkiraan kasar, bukan pengukuran.

### Ambang prioritas

Ambang ditentukan dari persentil 33,33 dan 66,67 luas label di data train (minimum 0,348%, median 1,809%, maksimum 10,902%), lalu diuji di data test. Ambang ini aturan buatan tim, bukan standar teknik sipil.

| Prioritas | Aturan luas | Jumlah gambar train |
|---|---|---|
| Rendah | < 1,383% | 1.239 |
| Sedang | 1,383% sampai < 2,335% | 1.238 |
| Tinggi | ≥ 2,335% | 1.240 |

Hasil di test set:

| Label \ Prediksi | Rendah | Sedang | Tinggi |
|---|---|---|---|
| Rendah | 28 | 16 | 3 |
| Sedang | 4 | 14 | 10 |
| Tinggi | 3 | 12 | 22 |

- Prioritas prediksi sama dengan label pada 64 dari 112 foto (57,1%).
- Meleset satu tingkat pada 42 foto dan dua tingkat pada 6 foto, sehingga 94,6% foto paling jauh meleset satu tingkat.
- Rata-rata selisih bertanda (prediksi dikurangi asli) +0,119 poin persen dan median +0,266 poin, dengan 74 foto kebesaran dan 38 foto kekecilan.
- Penyebab utama prioritas meleset adalah error acak yang hampir sama besar dengan lebar kelompok sedang (sekitar 0,95 poin).

### Kasus gagal

- Retak tidak terdeteksi sama sekali pada 2 gambar: `1839.rf...` dan `1921.rf...` (label 1,10% dan 0,84%).
- Salah ukur terbesar: `3306.rf...` (asli 0,79%, prediksi 4,96%), `3067.rf...` (asli 5,53%, prediksi 2,24%), `2426.rf...` (asli 1,02%, prediksi 4,21%), dan `1616.rf...` (asli 1,63%, prediksi 4,29%).

Setelah memeriksa 8 kasus dengan error terbesar secara visual, penyebabnya dikelompokkan menjadi empat:

1. **Mask lebih tebal dari retaknya.** Pada retak sangat tipis (`1616`), jalur retak ditemukan dengan benar, tetapi mask lebih lebar sehingga luas terhitung 4,29% dari 1,63%.
2. **Retak hanya terdeteksi sebagian.** Retak panjang atau bercabang (`1675`, `1794`, `1804`, `1974`) hanya tertangkap pada bagian yang tajam, sedangkan bagian yang kabur atau menyatu dengan noda dan bayangan terlewat, sehingga luas kekecilan.
3. **Tidak terdeteksi sama sekali.** `1839` berisi noda lembab dan cat mengelupas tanpa retak yang jelas, sedangkan `1921` berisi dinding bekisting dengan garis dan noda vertikal yang menyamarkan retak sangat tipis.
4. **Label tidak lengkap.** Pada `2243`, model mendeteksi retak horizontal yang tidak dilabel, sehingga luas prediksi tampak berlebih padahal modelnya benar.

Selain itu, luas dari kotak deteksi selalu jauh lebih besar dari luas asli pada retak panjang atau diagonal, yang menjadi alasan sistem memakai model segmentasi.

Tiap gambar di bawah terdiri dari tiga panel: label asli (hijau), hasil segmentasi, dan hasil deteksi.

![Mask lebih tebal dari retak (1616)](docs/gagal/1616.rf.c868.jpg)
![Hanya sebagian terdeteksi (1804)](docs/gagal/1804.rf.7e39.jpg)
![Tidak terdeteksi (1839)](docs/gagal/1839.rf.3495.jpg)
![Label tidak lengkap (2243)](docs/gagal/2243.rf.97ce.jpg)

### Contoh hasil yang baik

![Contoh hasil 1](docs/contoh/3266.rf.e869.jpg)
![Contoh hasil 2](docs/contoh/3376.rf.06fe.jpg)

## Keterbatasan

- Model hanya dilatih pada Crack-seg, sehingga hasil di foto lapangan bisa lebih rendah daripada angka test.
- Mask mAP50-95 rendah (0,233): tepi mask pada retak tipis belum presisi.
- Estimasi luas bersifat perkiraan kasar dan memengaruhi ketepatan prioritas (57,1%).
- Kecepatan diukur di GPU Tesla T4, sehingga di laptop akan berbeda.
- Foto tanpa data GPS tidak dapat ditampilkan di peta.
- Kecepatan juga diukur di CPU laptop demo (lihat tabel Hasil); angkanya akan berbeda di perangkat lain.
- Sebagian error terukur berasal dari label Crack-seg yang tidak lengkap atau meragukan (misalnya `2243` dan `1839`), bukan dari kesalahan model.

## Teknologi yang Digunakan

- **Python**: bahasa pemrograman utama.
- **Ultralytics YOLO26n**: deteksi dan instance segmentation.
- **OpenCV dan NumPy**: pengolahan gambar dan perhitungan luas.
- **Pillow**: membaca foto dan metadata EXIF.
- **Folium**: peta interaktif.
- **Streamlit dan streamlit-folium**: antarmuka aplikasi.

## Struktur Folder

```text
deteksi-retak-jalan/
├── app.py              # aplikasi utama
├── requirements.txt    # daftar dependensi
├── models/             # best_det.pt dan best_seg.pt
├── src/                # exif_utils.py (GPS) dan peta.py (peta)
├── scripts/            # uji foto lapangan dan hapus GPS sampel
├── notebooks/          # training dan ambang prioritas
├── samples/            # foto contoh tanpa GPS
├── docs/               # dokumentasi
├── README.md
└── LICENSE
```

## Tim Pengembang

| Anggota | Peran |
|---|---|
| Rizqi | Ketua tim, lokasi (GPS dan peta), dokumentasi |
| Adrian | Training dan evaluasi model |
| Yafi | Pengumpulan data dan foto lapangan |
| Adie | Aplikasi Streamlit dan pengawas teknis |

## Lisensi

Proyek ini menggunakan lisensi **GNU Affero General Public License v3.0 (AGPL-3.0)**. Lihat file `LICENSE`.