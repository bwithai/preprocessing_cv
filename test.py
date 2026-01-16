import cv2
import fitz
import numpy as np


def render_page_like_screenshot(page, dpi=600) -> np.ndarray:
    # Render at high DPI
    zoom = dpi / 72
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)

    # Convert RGB → BGR for OpenCV
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # Optional: downscale to match real screen resolution
    target_width = int(pix.width / 2)
    target_height = int(pix.height / 2)
    img = cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_NEAREST)

    return img