import os
from pathlib import Path

import cv2
import numpy as np

from v1.utils import validate_detection

# For PDF to image conversion
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    print("Warning: PyMuPDF not installed. Install with: pip install PyMuPDF")

# Your contour detector
from v1.contours1 import detect_by_contours_visual


# -----------------------------
# Render PDF page to image
# -----------------------------
def render_page(page, dpi=80) -> np.ndarray:
    zoom = dpi / 72
    mat = fitz.Matrix(zoom, zoom)

    pix = page.get_pixmap(matrix=mat, alpha=False)

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, 3
    )

    # RGB → BGR (OpenCV)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


# -----------------------------
# Process PDF
# -----------------------------
def process_pdf(pdf_path: str, output_dir: str):
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    print(f"Processing PDF: {pdf_path.name}")
    print(f"Total pages: {len(doc)}")

    for page_idx in range(len(doc)):
        page_number = page_idx + 1
        print(f"  → Page {page_number}")

        page = doc[page_idx]

        # Render page to image
        image = render_page(page)
        # image = render_page_like_screenshot(page)

        # Detect contours (ONLY contour-based)
        boxes = detect_by_contours_visual(image)

        print(f"    Found {len(boxes)} bounding boxes")

        # Draw bounding boxes (BLUE, thicker)
        for box in boxes:
            if not validate_detection(box, image.shape):
                continue
            x, y, w, h = box.x, box.y, box.w, box.h

            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),  # BLUE (BGR)
                # (0, 0, 0),  # BLUE (BGR) Black
                3  # thickness (increase as needed)
            )

        # Save output image
        output_path = output_dir / f"page_{page_number:03d}.jpg"
        cv2.imwrite(str(output_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])

    doc.close()
    print("\n✅ Done. Images saved to:", output_dir)


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pdf_contour_bbox_extractor.py <pdf_path>")
        sys.exit(1)

    pdf_file = sys.argv[1]
    output_folder = "output"

    process_pdf(pdf_file, output_folder)
