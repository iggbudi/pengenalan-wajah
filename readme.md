# Dokumentasi `train_faces.py`

Script `train_faces.py` bertanggung jawab menyiapkan dataset wajah, melatih model pengenal wajah LBPH (Local Binary Patterns Histograms), dan menyimpan model beserta metadatanya untuk digunakan kembali saat runtime (`kamera.py`). Bagian berikut mengurai setiap potongan kode agar alur kerjanya mudah diikuti.

## Import dan Konstanta Utama
```python
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

DATASET_DIR = Path("dataset/wajah")
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "lbph_face.yml"
LABELS_PATH = MODEL_DIR / "labels.json"
MODEL_CONFIG_PATH = MODEL_DIR / "model_config.json"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_TARGET_SIZE = (150, 150)
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_PER_PERSON = 50
DEFAULT_CONFIDENCE_THRESHOLD = 70.0
CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
FACE_MARGIN = 0.25
MIN_FACE_SIZE = (60, 60)
```
Bagian ini memuat library yang dibutuhkan dan menyiapkan konstanta global:
- `DATASET_DIR` menunjuk folder dataset terstruktur per identitas.
- `MODEL_DIR` hingga `MODEL_CONFIG_PATH` menentukan lokasi keluaran model, label, dan konfigurasi.
- `ALLOWED_EXTENSIONS` menyaring format gambar yang valid.
- Konstanta lain menjaga keseragaman preprocessing (mis. ukuran target 150x150, margin wajah, dan nama model deteksi Haar).

## Fungsi `parse_args`
```python
def parse_args():
    parser = argparse.ArgumentParser(description="Latih model LBPH dari dataset wajah.")
    parser.add_argument("--target-size", type=int, nargs=2, metavar=("W", "H"), default=DEFAULT_TARGET_SIZE,
                        help=f"Ukuran resize gambar (default: {DEFAULT_TARGET_SIZE[0]}x{DEFAULT_TARGET_SIZE[1]})")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Jumlah gambar per batch update (default: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--max-per-person", type=int, default=DEFAULT_MAX_PER_PERSON,
                        help=f"Batas jumlah gambar per orang (default: {DEFAULT_MAX_PER_PERSON})")
    return parser.parse_args()
```
Menyediakan opsi CLI untuk mengubah ukuran target, batch training, dan jumlah maksimal gambar per identitas. Argument parser menjaga fleksibilitas tanpa mengubah kode.

## Fungsi `collect_dataset_entries`
```python
def collect_dataset_entries(dataset_dir: Path, max_per_person: int) -> Tuple[List[Tuple[int, List[Path]]], Dict[int, str]]:
    ...
```
Tugas utama fungsi ini:
- Validasi keberadaan direktori dataset.
- Iterasi setiap folder identitas, mem-filter file berdasarkan ekstensi.
- Membatasi jumlah gambar per identitas (`max_per_person`).
- Membuat `label_map` (ID numerik -> nama folder) dan `entries` (ID dan daftar path gambar) yang akan dipakai saat pelatihan.

## Fungsi `load_face_detector`
```python
def load_face_detector() -> cv2.CascadeClassifier:
    ...
```
Memuat Haar cascade bawaan OpenCV. Fokusnya memastikan file ada dan classifier tidak kosong. Detektor ini dipakai kembali untuk mengekstrak ROI wajah dari setiap gambar dataset.

## Fungsi `detect_face_region`
```python
def detect_face_region(image: np.ndarray, face_detector: cv2.CascadeClassifier) -> Optional[np.ndarray]:
    ...
```
Langkah-langkah penting:
1. Menjalankan deteksi wajah pada citra grayscale.
2. Memilih wajah dengan area terbesar (mengurangi potensi memilih wajah background).
3. Menambahkan margin (`FACE_MARGIN`) agar crop tidak terlalu rapat.
4. Mengembalikan ROI (region of interest) wajah atau `None` bila tidak ditemukan.

## Fungsi `read_and_resize`
```python
def read_and_resize(image_path: Path, target_size: Tuple[int, int], face_detector: cv2.CascadeClassifier) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    ...
```
Untuk setiap file dataset:
- Membaca gambar dalam mode grayscale.
- Memanggil `detect_face_region` demi konsistensi area wajah.
- Jika wajah tidak ditemukan, memberi peringatan dan memakai seluruh frame (agar dataset yang sudah ada tetap terpakai).
- Melakukan equalization (`cv2.equalizeHist`) guna menormalisasi pencahayaan.
- Mengubah ukuran ROI ke `target_size` agar input model selalu homogen.

## Fungsi `train_and_save`
```python
def train_and_save(entries: Sequence[Tuple[int, Sequence[Path]]],
                   label_map: Dict[int, str],
                   target_size: Tuple[int, int],
                   batch_size: int,
                   face_detector: cv2.CascadeClassifier):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    ...
```
Pipeline utama pelatihan:
1. Membuat instance `LBPHFaceRecognizer`.
2. Mengiterasi seluruh entri dataset, memanggil `read_and_resize` untuk setiap gambar.
3. Mengumpulkan citra dan label dalam batch. Ketika ukuran batch terpenuhi, jalankan `recognizer.train` (batch pertama) atau `recognizer.update` (batch berikutnya). Kepatuhan batching membantu mengontrol konsumsi memori pada dataset besar.
4. Setelah loop selesai, memicu flush terakhir dan memastikan minimal satu batch berhasil dilatih.
5. Menyimpan model (`lbph_face.yml`) dan `label_map` (JSON).
6. Menulis `model_config.json` berisi `target_size`, `confidence_threshold`, dan nama cascade; file ini digunakan `kamera.py` agar preprocessing saat runtime identik dengan yang dilakukan di sini.

## Fungsi `main`
```python
def main():
    args = parse_args()
    entries, label_map = collect_dataset_entries(DATASET_DIR, args.max_per_person)
    face_detector = load_face_detector()
    train_and_save(entries, label_map, tuple(args.target_size), args.batch_size, face_detector)
```
`main()` menyatukan semua komponen:
1. Membaca argumen pengguna.
2. Mengumpulkan dataset terstruktur.
3. Memuat detektor wajah.
4. Menjalankan proses training lengkap dengan konfigurasi yang diberikan.

## Alur Kerja Singkat
1. Persiapan: pastikan dataset berada pada `dataset/wajah/<nama_person>/<file>.jpg`.
2. Eksekusi: jalankan `python train_faces.py` (tambahkan argumen bila perlu).
3. Hasil: model LBPH, label, dan konfigurasi disimpan ke folder `models/` untuk dipakai oleh aplikasi login wajah (`kamera.py`).

Dengan memahami struktur ini, Anda dapat menyesuaikan parameter, mengganti detektor, atau memodifikasi preprocessing sesuai kebutuhan sistem pengenalan wajah yang sedang dikembangkan.

## Integrasi dengan `kamera.py`

Model LBPH yang dihasilkan oleh `train_faces.py` dimanfaatkan penuh oleh aplikasi login wajah pada `kamera.py`. File ini memuat model (`lbph_face.yml`), label (`labels.json`), dan metadata (`model_config.json`) untuk menghadirkan proses login berbasis wajah yang konsisten dengan tahap pelatihan.

### Import, Konstanta, dan Konteks UI
```python
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import tkinter as tk
from tkinter import messagebox, ttk

...  # konstanta CASCADE_FILENAME, INSTRUCTION_TEXT, TARGET_SIZE, dll.
```
- `cv2` menangani kamera, deteksi, dan prediksi wajah.
- `tkinter` membangun antarmuka portal login dan dashboard.
- Konstanta seperti `MODEL_PATH`, `LABELS_PATH`, dan `MODEL_CONFIG_PATH` menunjuk file keluaran dari `train_faces.py`.
- `DEFAULT_CONFIDENCE_THRESHOLD` dan `DEFAULT_TARGET_SIZE` disinkronkan dengan metadata pelatihan sehingga hasil prediksi konsisten.

### Utilitas Audio dan Capture
```python
def play_capture_sound():
    ...


def capture_frame(frame, output_dir="captures", quality=95):
    ...
```
`play_capture_sound` menyalakan notifikasi bunyi (jika tersedia) saat gambar disimpan. `capture_frame` memanfaatkan OpenCV untuk menyimpan foto ke folder `captures` sebagai arsip atau bahan retraining. Struktur penamaan timestamp mempermudah pelacakan.

### Memuat Model dan Konfigurasi
```python
def load_face_detector():
    ...


def load_model_config() -> Dict[str, object]:
    ...


def load_face_recognizer():
    ...
```
- `load_face_detector` memuat cascade Haar yang sama dengan yang dipakai saat training.
- `load_model_config` membaca `model_config.json` yang disimpan oleh `train_faces.py` untuk mengambil `target_size` dan `confidence_threshold` terbaru.
- `load_face_recognizer` menjadi penghubung langsung ke model LBPH terlatih: membaca file model, memulihkan label ID → nama, dan mengembalikan konfigurasi agar proses inferensi memakai preprocessing identik.

### Anotasi Wajah
```python
def annotate_face(frame, name, confidence, position):
    ...
```
Fungsi kecil ini menambahkan teks nama + skor ke frame kamera untuk memberi konteks visual kepada pengguna saat login.

### Kelas `FaceLoginApp`
Seluruh alur UI berada dalam kelas ini.

#### Inisialisasi (`__init__`)
```python
self.root = tk.Tk()
...
self.face_detector = load_face_detector()
self.face_recognizer, self.label_map, config = load_face_recognizer()
self._apply_model_config(config)
```
- Membangun jendela portal dengan tombol “Login dengan Wajah” dan “Muat Ulang Model”.
- Memuat detektor wajah serta model LBPH terlatih. Jika file model belum ada, tombol login dinonaktifkan dan pengguna diarahkan untuk melatih model terlebih dahulu.

#### Sinkronisasi Konfigurasi (`_apply_model_config`)
```python
def _apply_model_config(self, config: Dict[str, object]):
    ...
```
Menerapkan nilai `target_size` dan `confidence_threshold` dari metadata agar cocok dengan apa yang digunakan `train_faces.py`. Penanganan error memastikan fallback ke default jika nilai tidak valid.

#### Memperbarui Model (`reload_model`)
```python
def reload_model(self):
    ...
```
Memberi opsi pemuatan ulang saat pengguna selesai melatih ulang model. Fungsi ini memanggil ulang `load_face_recognizer`, memperbarui label map, dan mengaktifkan tombol login bila model tersedia.

#### Memulai Login (`start_login`)
```python
def start_login(self):
    ...
```
Validasi kesiapan detektor dan model lalu meluncurkan thread pengenalan wajah sehingga UI tetap responsif.

#### Thread Pengenalan (`_run_face_session` dan `_capture_loop`)
```python
def _run_face_session(self):
    ...

def _capture_loop(self) -> Tuple[Optional[str], bool]:
    ...
```
- `_run_face_session` menjalankan `_capture_loop` pada thread daemon dan mengembalikan hasilnya ke thread UI.
- `_capture_loop` membuka kamera (`cv2.VideoCapture`), mendeteksi wajah dengan cascade Haar, melakukan preprocessing (grayscale, equalize, resize) sesuai metadata, lalu memanggil `self.face_recognizer.predict`. Jika confidence berada di bawah threshold, nama dari `label_map` ditetapkan dan login dinyatakan sukses.
- Pengguna dapat menekan `C` untuk menyimpan foto baru atau `Q` untuk membatalkan autentikasi.

#### Pasca-Sesi (`_on_session_finished`)
```python
def _on_session_finished(self, recognized_name: Optional[str], aborted: bool, error: Optional[Exception]):
    ...
```
Menangani tiga cabang hasil:
1. **Sukses** – menunjukkan pop up “Login Berhasil” dan memanggil dashboard.
2. **Batal** – memperbarui status bahwa pengguna membatalkan proses.
3. **Gagal/Kesalahan** – menampilkan pesan error dan siap untuk percobaan ulang.

#### Dashboard Mockup (`show_dashboard`)
```python
def show_dashboard(self, user_name: str):
    ...
```
Membuka jendela baru berisi ringkasan arsip dan tombol tindakan cepat sebagai contoh integrasi setelah autentikasi. Nama pengguna yang dikenali disisipkan untuk pengalaman personal.

#### Penutupan Aplikasi (`on_close` dan `run`)
```python
def on_close(self):
    ...

def run(self):
    self.root.mainloop()
```
`on_close` mencegah jendela ditutup saat proses login masih berjalan, sedangkan `run` memulai event loop Tkinter.

### Entry Point
```python
if __name__ == "__main__":
    app = FaceLoginApp()
    app.run()
```
Menjalankan aplikasi portal. Dengan demikian, model yang dilatih oleh `train_faces.py` langsung dipakai untuk autentikasi wajah sebelum menampilkan dashboard Sistem Informasi Kearsipan.
