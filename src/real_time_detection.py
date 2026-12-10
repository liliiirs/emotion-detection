import os
import json
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from overlay import overlay_image

# ======================================================
# 1. PATH DASAR PROJEK
# ======================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "model", "emotion_cnn.keras")
label_map_path = os.path.join(BASE_DIR, "model", "label_map.json")
cascade_path = os.path.join(BASE_DIR, "haarcascade", "haarcascade_frontalface_default.xml")
emoji_dir = os.path.join(BASE_DIR, "emoji")

# ======================================================
# 2. LOAD MODEL & LABEL MAP
# ======================================================
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")

if not os.path.exists(label_map_path):
    raise FileNotFoundError(f"label_map.json tidak ditemukan: {label_map_path}")

with open(label_map_path, "r") as f:
    idx_to_label = json.load(f)

print("Label map:", idx_to_label)

model = load_model(model_path)
print("Model loaded:", model_path)

# ======================================================
# 3. LOAD HAAR CASCADE
# ======================================================
if not os.path.exists(cascade_path):
    raise FileNotFoundError(f"Haarcascade tidak ditemukan: {cascade_path}")

face_cascade = cv2.CascadeClassifier(cascade_path)

# ======================================================
# 4. LOAD EMOJI
# ======================================================
# Nama file di folder emoji harus cocok dengan label, misal: angry.png, happy.png, dst.
emoji_cache = {}

for idx, label in idx_to_label.items():
    filename = f"{label}.png"
    filepath = os.path.join(emoji_dir, filename)
    if os.path.exists(filepath):
        # Baca dengan alpha channel
        emoji_img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        emoji_cache[label] = emoji_img
        print(f"Emoji loaded: {label} -> {filepath}")
    else:
        print(f"[WARNING] Emoji untuk '{label}' tidak ditemukan di {filepath}")

# ======================================================
# 5. FUNGSI PREDIKSI EMOSI
# ======================================================
def predict_emotion(face_img_gray):
    """
    face_img_gray: image grayscale wajah (H x W)
    """
    img = cv2.resize(face_img_gray, (48, 48))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)  # (48,48,1)
    img = np.expand_dims(img, axis=0)   # (1,48,48,1)

    preds = model.predict(img, verbose=0)
    class_idx = int(np.argmax(preds))
    emotion_label = idx_to_label[str(class_idx)] if isinstance(idx_to_label, dict) else idx_to_label[class_idx]
    confidence = float(np.max(preds))
    return emotion_label, confidence

# ======================================================
# 6. MAIN LOOP: KAMERA REALTIME
# ======================================================
def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Tidak bisa membuka kamera.")
        return

    print("Tekan 'q' untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror (opsional)
        frame = cv2.flip(frame, 1)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Deteksi wajah
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(50, 50)
        )

        for (x, y, w, h) in faces:
            face_roi_gray = gray[y:y+h, x:x+w]

            # Prediksi emosi
            emotion, conf = predict_emotion(face_roi_gray)

            # Gambar kotak wajah
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            # Tulis label
            text = f"{emotion} ({conf*100:.1f}%)"
            cv2.putText(frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # Tempel emoji (kalau ada)
            if emotion in emoji_cache:
                emoji_img = emoji_cache[emotion]
                # Letakkan di atas kotak wajah
                emoji_size = (w, w)  # bisa kamu kecil/besarkan
                frame = overlay_image(frame, emoji_img, x, y - w - 10, overlay_size=emoji_size)

        cv2.imshow("Emotion Detection", frame)

        # Tombol keluar
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
