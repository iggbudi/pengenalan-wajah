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


def parse_args():
    parser = argparse.ArgumentParser(description="Latih model LBPH dari dataset wajah.")
    parser.add_argument("--target-size", type=int, nargs=2, metavar=("W", "H"), default=DEFAULT_TARGET_SIZE,
                        help=f"Ukuran resize gambar (default: {DEFAULT_TARGET_SIZE[0]}x{DEFAULT_TARGET_SIZE[1]})")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Jumlah gambar per batch update (default: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--max-per-person", type=int, default=DEFAULT_MAX_PER_PERSON,
                        help=f"Batas jumlah gambar per orang (default: {DEFAULT_MAX_PER_PERSON})")
    return parser.parse_args()


def collect_dataset_entries(dataset_dir: Path, max_per_person: int) -> Tuple[List[Tuple[int, List[Path]]], Dict[int, str]]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {dataset_dir}")

    entries: List[Tuple[int, List[Path]]] = []
    label_map: Dict[int, str] = {}
    current_id = 0

    for person_dir in sorted(dataset_dir.iterdir()):
        if not person_dir.is_dir():
            continue

        image_paths = [p for p in sorted(person_dir.glob("*")) if p.suffix.lower() in ALLOWED_EXTENSIONS]
        if not image_paths:
            continue

        if max_per_person > 0:
            image_paths = image_paths[:max_per_person]

        label_map[current_id] = person_dir.name
        entries.append((current_id, image_paths))
        current_id += 1

    if not entries:
        raise RuntimeError("Tidak ada gambar yang valid pada dataset.")

    return entries, label_map


def load_face_detector() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / CASCADE_FILENAME
    if not cascade_path.exists():
        raise FileNotFoundError(f"File cascade tidak ditemukan: {cascade_path}")
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError("Gagal memuat model deteksi wajah.")
    return detector


def detect_face_region(image: np.ndarray, face_detector: cv2.CascadeClassifier) -> Optional[np.ndarray]:
    faces = face_detector.detectMultiScale(
        image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=MIN_FACE_SIZE,
    )
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
    x2, y2 = x + w, y + h

    if FACE_MARGIN > 0.0:
        margin_x = int(w * FACE_MARGIN / 2)
        margin_y = int(h * FACE_MARGIN / 2)
        x = max(x - margin_x, 0)
        y = max(y - margin_y, 0)
        x2 = min(x2 + margin_x, image.shape[1])
        y2 = min(y2 + margin_y, image.shape[0])

    face = image[y:y2, x:x2]
    if face.size == 0:
        return None
    return face


def read_and_resize(image_path: Path, target_size: Tuple[int, int], face_detector: cv2.CascadeClassifier) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Lewati file (tidak dapat dibaca): {image_path}")

    face_roi = detect_face_region(image, face_detector)
    if face_roi is None:
        print(f"Peringatan: wajah tidak ditemukan pada {image_path}, gunakan seluruh frame.")
        roi = image
    else:
        roi = face_roi

    roi = cv2.equalizeHist(roi)
    return cv2.resize(roi, target_size)


def train_and_save(entries: Sequence[Tuple[int, Sequence[Path]]], label_map: Dict[int, str], target_size: Tuple[int, int], batch_size: int, face_detector: cv2.CascadeClassifier):
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    batch_images: List[np.ndarray] = []
    batch_labels: List[int] = []
    trained = False
    total_images = 0

    def flush_batch():
        nonlocal batch_images, batch_labels, trained
        if not batch_images:
            return
        labels_array = np.array(batch_labels)
        if not trained:
            recognizer.train(batch_images, labels_array)
            trained = True
        else:
            recognizer.update(batch_images, labels_array)
        batch_images = []
        batch_labels = []

    for label_id, image_paths in entries:
        for image_path in image_paths:
            try:
                resized = read_and_resize(image_path, target_size, face_detector)
            except ValueError as err:
                print(err)
                continue

            batch_images.append(resized)
            batch_labels.append(label_id)
            total_images += 1

            if len(batch_images) >= batch_size:
                flush_batch()
                print(f"Dilatih {total_images} gambar...")

    flush_batch()
    if total_images:
        print(f"Dilatih {total_images} gambar total.")

    if not trained:
        raise RuntimeError("Tidak ada gambar yang dapat digunakan untuk pelatihan.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    recognizer.write(str(MODEL_PATH))

    with LABELS_PATH.open("w", encoding="utf-8") as fp:
        json.dump(label_map, fp, ensure_ascii=False, indent=2)

    metadata = {
        "target_size": [int(target_size[0]), int(target_size[1])],
        "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "cascade": CASCADE_FILENAME,
    }
    with MODEL_CONFIG_PATH.open("w", encoding="utf-8") as fp:
        json.dump(metadata, fp, ensure_ascii=False, indent=2)

    print(f"Model tersimpan di {MODEL_PATH}")
    print(f"Label map tersimpan di {LABELS_PATH}")
    print(f"Konfigurasi model tersimpan di {MODEL_CONFIG_PATH}")


def main():
    args = parse_args()
    entries, label_map = collect_dataset_entries(DATASET_DIR, args.max_per_person)
    face_detector = load_face_detector()
    train_and_save(entries, label_map, tuple(args.target_size), args.batch_size, face_detector)


if __name__ == "__main__":
    main()
