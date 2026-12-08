import os

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class PrivacyProtector:
    """Lightweight CPU privacy protector that blurs faces and ID-like text regions before storage or VLM calls."""

    def __init__(self):
        self.face_cascade = None
        if CV2_AVAILABLE:
            cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.exists(cascade_path):
                self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def blur_sensitive_regions(self, img_path: str, category: str = "") -> dict:
        """
        Blurs detected faces and (for ID Cards / Wallets) high-density text/number strips in-place.
        Returns metadata about what was blurred.
        """
        if not CV2_AVAILABLE or not os.path.exists(img_path):
            return {"blurred": False, "faces_blurred": 0, "id_regions_blurred": 0}

        img = cv2.imread(img_path)
        if img is None:
            return {"blurred": False, "faces_blurred": 0, "id_regions_blurred": 0}

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces_blurred = 0
        id_regions_blurred = 0

        # 1. Blur any human faces (e.g., on ID cards, selfies, bystanders)
        if self.face_cascade is not None:
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(max(24, w // 25), max(24, h // 25))
            )
            for (x, y, fw, fh) in faces:
                pad_x = int(fw * 0.1)
                pad_y = int(fh * 0.1)
                x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
                x2, y2 = min(w, x + fw + pad_x), min(h, y + fh + pad_y)
                roi = img[y1:y2, x1:x2]
                if roi.size > 0:
                    img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (51, 51), 30)
                    faces_blurred += 1

        # 2. For ID cards / wallets / cards, blur dense horizontal text/number bands (roll numbers, card numbers)
        cat_lower = (category or "").lower()
        is_sensitive_doc = any(k in cat_lower for k in ["id", "card", "wallet", "document", "licence", "license"])
        if is_sensitive_doc:
            # Morphological gradient to find high-contrast horizontal text lines
            kernel_grad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel_grad)
            _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            kernel_horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, w // 35), 3))
            connected = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel_horiz)
            contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                aspect = cw / max(1, ch)
                # Typical text/ID number strip: wide, relatively short, not full-image border
                if 2.2 <= aspect <= 18.0 and (w * 0.08) <= cw <= (w * 0.75) and (h * 0.015) <= ch <= (h * 0.14):
                    roi = img[y:y + ch, x:x + cw]
                    if roi.size > 0:
                        img[y:y + ch, x:x + cw] = cv2.GaussianBlur(roi, (35, 35), 20)
                        id_regions_blurred += 1

        if faces_blurred > 0 or id_regions_blurred > 0:
            cv2.imwrite(img_path, img)

        return {
            "blurred": (faces_blurred > 0 or id_regions_blurred > 0),
            "faces_blurred": faces_blurred,
            "id_regions_blurred": id_regions_blurred,
        }
