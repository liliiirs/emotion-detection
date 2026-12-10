import cv2
import numpy as np

def overlay_image(frame, img_overlay, x, y, overlay_size=None):
    """
    Menempelkan gambar PNG (dengan alpha) ke frame OpenCV (BGR).
    x, y = posisi kiri-atas.
    overlay_size = (w, h) baru (opsional).
    """
    if img_overlay is None:
        return frame

    # Resize jika diminta
    if overlay_size is not None:
        img_overlay = cv2.resize(img_overlay, overlay_size, interpolation=cv2.INTER_AREA)

    h, w, _ = img_overlay.shape

    # Batas aman biar gak keluar frame
    if x >= frame.shape[1] or y >= frame.shape[0]:
        return frame

    y1, y2 = max(0, y), min(frame.shape[0], y + h)
    x1, x2 = max(0, x), min(frame.shape[1], x + w)

    overlay_y1 = max(0, -y)
    overlay_y2 = overlay_y1 + (y2 - y1)
    overlay_x1 = max(0, -x)
    overlay_x2 = overlay_x1 + (x2 - x1)

    # Pisah channel BGR dan alpha
    if img_overlay.shape[2] == 4:
        overlay = img_overlay[overlay_y1:overlay_y2, overlay_x1:overlay_x2, :3]
        mask = img_overlay[overlay_y1:overlay_y2, overlay_x1:overlay_x2, 3:] / 255.0
    else:
        overlay = img_overlay[overlay_y1:overlay_y2, overlay_x1:overlay_x2, :3]
        mask = np.ones_like(overlay[:, :, :1], dtype=float)

    roi = frame[y1:y2, x1:x2]

    blended = (1.0 - mask) * roi + mask * overlay
    frame[y1:y2, x1:x2] = blended.astype(np.uint8)

    return frame

