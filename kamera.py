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

try:
    import winsound
except ImportError:  # Non-Windows fallback
    winsound = None

CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
INSTRUCTION_TEXT = "Tekan C untuk capture | Tekan Q untuk batalkan"
CAPTURE_ALERT_TEXT = "Capture berhasil"
LOGIN_SUCCESS_TEXT = "Login Berhasil"
MODEL_PATH = Path("models/lbph_face.yml")
LABELS_PATH = Path("models/labels.json")
MODEL_CONFIG_PATH = Path("models/model_config.json")
DEFAULT_CONFIDENCE_THRESHOLD = 70.0
DEFAULT_TARGET_SIZE = (200, 200)
WINDOW_TITLE = "Login Kamera"


def play_capture_sound():
    if winsound is None:
        return
    try:
        winsound.MessageBeep()
    except RuntimeError:
        pass


def capture_frame(frame, output_dir="captures", quality=95):
    os.makedirs(output_dir, exist_ok=True)
    filename = datetime.now().strftime("capture_%Y%m%d_%H%M%S.jpg")
    filepath = os.path.join(output_dir, filename)

    params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    if cv2.imwrite(filepath, frame, params):
        print(f"Frame tersimpan di {filepath}")
        play_capture_sound()
        return filepath
    print("Gagal menyimpan frame.")
    return None


def load_face_detector():
    cascade_path = os.path.join(cv2.data.haarcascades, CASCADE_FILENAME)
    if not os.path.exists(cascade_path):
        raise FileNotFoundError(f"File cascade tidak ditemukan di {cascade_path}")
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("Gagal memuat model deteksi wajah.")
    return detector


def load_model_config() -> Dict[str, object]:
    config = {
        "target_size": list(DEFAULT_TARGET_SIZE),
        "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
    }
    if not MODEL_CONFIG_PATH.exists():
        return config

    try:
        with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as fp:
            raw = json.load(fp)
    except (json.JSONDecodeError, OSError) as err:
        print(f"Gagal membaca konfigurasi model: {err}")
        return config

    if isinstance(raw, dict):
        target = raw.get("target_size")
        if isinstance(target, (list, tuple)) and len(target) == 2:
            try:
                config["target_size"] = [int(target[0]), int(target[1])]
            except (TypeError, ValueError):
                pass
        threshold = raw.get("confidence_threshold")
        if threshold is not None:
            try:
                config["confidence_threshold"] = float(threshold)
            except (TypeError, ValueError):
                pass
    return config


def load_face_recognizer():
    config = load_model_config()
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        print("Model pengenalan wajah belum tersedia. Jalankan train_faces.py terlebih dahulu.")
        return None, {}, config

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))

    try:
        with LABELS_PATH.open("r", encoding="utf-8") as fp:
            raw_map = json.load(fp)
    except (json.JSONDecodeError, OSError) as err:
        raise RuntimeError(f"Gagal memuat label: {err}") from err

    label_map = {int(k): v for k, v in raw_map.items()}
    return recognizer, label_map, config


def annotate_face(frame, name, confidence, position):
    x, y = position
    label = name
    if confidence is not None:
        label = f"{label} ({confidence:.0f})"

    cv2.putText(
        frame,
        label,
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


class FaceLoginApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Sistem Informasi Kearsipan - Portal")
        self.root.geometry("480x300")
        self.status_var = tk.StringVar(value="Silakan gunakan tombol untuk login dengan wajah.")
        self.dashboard_window: Optional[tk.Toplevel] = None
        self.running = False
        self.recognition_thread: Optional[threading.Thread] = None
        self.face_detector = None
        self.face_recognizer = None
        self.label_map: Dict[int, str] = {}
        self.target_size = DEFAULT_TARGET_SIZE
        self.confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD

        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill="both", expand=True)

        title_label = ttk.Label(main_frame, text="Portal Sistem Informasi Kearsipan", font=("Segoe UI", 16, "bold"))
        title_label.pack(pady=(0, 12))

        subtitle = ttk.Label(main_frame, text="Gunakan autentikasi wajah untuk melanjutkan.")
        subtitle.pack(pady=(0, 20))

        self.login_button = ttk.Button(main_frame, text="Login dengan Wajah", command=self.start_login)
        self.login_button.pack(pady=(0, 12))

        self.reload_button = ttk.Button(main_frame, text="Muat Ulang Model", command=self.reload_model)
        self.reload_button.pack()

        status_label = ttk.Label(main_frame, textvariable=self.status_var, wraplength=360, justify="center")
        status_label.pack(pady=(20, 0))

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        try:
            self.face_detector = load_face_detector()
        except Exception as err:
            self.face_detector = None
            self.status_var.set("Detektor wajah gagal dimuat.")
            messagebox.showerror("Kesalahan", f"{err}")
            self.login_button.configure(state="disabled")
            return

        self.face_recognizer, self.label_map, config = load_face_recognizer()
        self._apply_model_config(config)

        if self.face_recognizer is None:
            self.status_var.set("Model pengenalan wajah belum tersedia. Latih model terlebih dahulu.")
            self.login_button.configure(state="disabled")

    def _apply_model_config(self, config: Dict[str, object]):
        target = config.get("target_size", DEFAULT_TARGET_SIZE)
        if isinstance(target, (list, tuple)) and len(target) == 2:
            try:
                self.target_size = (int(target[0]), int(target[1]))
            except (TypeError, ValueError):
                self.target_size = DEFAULT_TARGET_SIZE
        else:
            self.target_size = DEFAULT_TARGET_SIZE

        try:
            self.confidence_threshold = float(config.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
        except (TypeError, ValueError):
            self.confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD

    def reload_model(self):
        recognizer, label_map, config = load_face_recognizer()
        self.face_recognizer = recognizer
        self.label_map = label_map
        self._apply_model_config(config)

        if self.face_recognizer is None:
            self.status_var.set("Model pengenalan belum tersedia.")
            self.login_button.configure(state="disabled")
        else:
            self.status_var.set("Model siap digunakan. Tekan tombol untuk login.")
            self.login_button.configure(state="normal")

    def start_login(self):
        if self.running:
            return
        if self.face_detector is None:
            messagebox.showerror("Kesalahan", "Detektor wajah belum siap.")
            return
        if self.face_recognizer is None:
            messagebox.showinfo("Informasi", "Model belum tersedia. Latih atau muat ulang model terlebih dahulu.")
            return

        self.running = True
        self.status_var.set("Autentikasi wajah sedang berjalan...")
        self.login_button.configure(state="disabled")

        self.recognition_thread = threading.Thread(target=self._run_face_session, daemon=True)
        self.recognition_thread.start()

    def _run_face_session(self):
        recognized_name: Optional[str] = None
        aborted = False
        error: Optional[Exception] = None
        try:
            recognized_name, aborted = self._capture_loop()
        except Exception as err:
            error = err
        finally:
            self.root.after(0, self._on_session_finished, recognized_name, aborted, error)

    def _capture_loop(self) -> Tuple[Optional[str], bool]:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError("Tidak dapat membuka kamera.")

        recognized_name: Optional[str] = None
        aborted = False
        last_capture_time = 0.0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    raise RuntimeError("Gagal membaca frame dari kamera.")

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_detector.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(60, 60),
                )

                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                    name = "Unknown"
                    confidence = None

                    roi_gray = gray[y : y + h, x : x + w]
                    if roi_gray.size > 0:
                        roi_gray = cv2.equalizeHist(roi_gray)
                        resized = cv2.resize(roi_gray, self.target_size)
                        label_id, confidence = self.face_recognizer.predict(resized)
                        if confidence <= self.confidence_threshold:
                            name = self.label_map.get(label_id, "Unknown")

                    annotate_face(frame, name, confidence, (x, y))

                    if name != "Unknown":
                        recognized_name = name
                        cv2.putText(
                            frame,
                            LOGIN_SUCCESS_TEXT,
                            (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0, 255, 0),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.imshow(WINDOW_TITLE, frame)
                        cv2.waitKey(600)
                        return recognized_name, aborted

                cv2.putText(
                    frame,
                    INSTRUCTION_TEXT,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                if time.time() - last_capture_time <= 1.5:
                    cv2.putText(
                        frame,
                        CAPTURE_ALERT_TEXT,
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                cv2.imshow(WINDOW_TITLE, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    aborted = True
                    break
                if key == ord('c'):
                    saved_path = capture_frame(frame)
                    if saved_path:
                        last_capture_time = time.time()

            return recognized_name, aborted
        finally:
            cap.release()
            cv2.destroyAllWindows()

    def _on_session_finished(self, recognized_name: Optional[str], aborted: bool, error: Optional[Exception]):
        self.running = False
        self.login_button.configure(state="normal")

        if error is not None:
            self.status_var.set("Terjadi kesalahan saat autentikasi.")
            messagebox.showerror("Kesalahan", f"{error}")
            return

        if recognized_name:
            self.status_var.set(f"Login berhasil untuk {recognized_name}.")
            messagebox.showinfo("Login Berhasil", f"Selamat datang, {recognized_name}!")
            self.show_dashboard(recognized_name)
        elif aborted:
            self.status_var.set("Autentikasi dibatalkan oleh pengguna.")
        else:
            self.status_var.set("Tidak ada wajah yang dikenali. Coba lagi.")

    def show_dashboard(self, user_name: str):
        if self.dashboard_window is not None and self.dashboard_window.winfo_exists():
            self.dashboard_window.destroy()

        dash = tk.Toplevel(self.root)
        dash.title("Dashboard Sistem Informasi Kearsipan")
        dash.geometry("640x420")
        self.dashboard_window = dash

        frame = ttk.Frame(dash, padding=20)
        frame.pack(fill="both", expand=True)

        header = ttk.Label(frame, text="Dashboard Sistem Informasi Kearsipan", font=("Segoe UI", 16, "bold"))
        header.pack(pady=(0, 12))

        welcome = ttk.Label(frame, text=f"Selamat datang, {user_name}.", font=("Segoe UI", 12))
        welcome.pack(pady=(0, 20))

        summary_frame = ttk.LabelFrame(frame, text="Ringkasan Arsip")
        summary_frame.pack(fill="x")
        ttk.Label(summary_frame, text="Total Arsip: 1.250").pack(anchor="w", padx=12, pady=4)
        ttk.Label(summary_frame, text="Arsip Aktif: 320").pack(anchor="w", padx=12, pady=4)
        ttk.Label(summary_frame, text="Arsip Inaktif: 930").pack(anchor="w", padx=12, pady=4)

        action_frame = ttk.LabelFrame(frame, text="Tindakan Cepat")
        action_frame.pack(fill="x", pady=(20, 0))
        ttk.Button(action_frame, text="Lihat Arsip Masuk").pack(fill="x", padx=12, pady=4)
        ttk.Button(action_frame, text="Tambah Arsip Baru").pack(fill="x", padx=12, pady=4)
        ttk.Button(action_frame, text="Cari Arsip").pack(fill="x", padx=12, pady=4)

        dash.transient(self.root)
        dash.grab_set()

    def on_close(self):
        if self.running:
            messagebox.showinfo("Sedang Berjalan", "Tunggu proses autentikasi selesai atau batalkan dengan menekan Q.")
            return
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = FaceLoginApp()
    app.run()
