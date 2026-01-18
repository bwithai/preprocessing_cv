#!/usr/bin/env python3
"""
pdf_multi_detector_merge.py

- Renders PDF pages to images (PyMuPDF)
- Runs contour / edge / color detectors (visual versions you already have)
- Validates boxes, merges overlapping boxes (IoU-based greedy merge)
- Draws BLUE / thick bounding boxes on original page image and saves output images

Usage:
    python pdf_multi_detector_merge.py input.pdf output_dir
"""

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

# PyMuPDF for PDF -> image
try:
    import fitz
except Exception as e:
    raise RuntimeError("PyMuPDF (fitz) is required. Install with: pip install PyMuPDF") from e

from v1.contours1 import detect_by_contours_visual
from v1.by_edge import detect_by_edges_visual
from v1.by_color1 import detect_by_color_visual
from v1.utils import validate_detection


# Local BoundingBox dataclass for convenience (works with objects that have x,y,w,h)
@dataclass
class BoundingBox:
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    def area(self) -> int:
        return int(self.w * self.h)

    def to_tuple(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.x2, self.y2)

    @staticmethod
    def from_any(box_like) -> 'BoundingBox':
        """
        Convert an object with attributes x,y,w,h (or a tuple) to BoundingBox.
        """
        if hasattr(box_like, "x") and hasattr(box_like, "y"):
            return BoundingBox(int(box_like.x), int(box_like.y), int(box_like.w), int(box_like.h))
        elif isinstance(box_like, (tuple, list)) and len(box_like) == 4:
            x1, y1, x2, y2 = box_like
            return BoundingBox(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
        else:
            raise ValueError("Cannot convert to BoundingBox: %r" % (box_like,))


# -----------------------------
# Utility: IoU between two BoundingBox
# -----------------------------
def iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    x1 = max(box_a.x, box_b.x)
    y1 = max(box_a.y, box_b.y)
    x2 = min(box_a.x2, box_b.x2)
    y2 = min(box_a.y2, box_b.y2)

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h
    union_area = box_a.area() + box_b.area() - inter_area
    if union_area == 0:
        return 0.0
    return inter_area / union_area


# -----------------------------
# Greedy merge: union of overlapping boxes (IoU threshold)
# -----------------------------
def merge_overlapping_boxes(boxes: List[BoundingBox], iou_threshold: float = 0.3) -> List[BoundingBox]:
    """
    Greedy merge of overlapping boxes. Pick the largest area box, merge any boxes with IoU>threshold
    by taking union (min x,y and max x2,y2). Repeat until boxes exhausted.
    """
    boxes = boxes.copy()
    # sort by area descending
    boxes.sort(key=lambda b: b.area(), reverse=True)
    merged = []

    while boxes:
        base = boxes.pop(0)
        to_merge = []
        remaining = []
        for other in boxes:
            if iou(base, other) > iou_threshold:
                to_merge.append(other)
            else:
                remaining.append(other)

        # compute union of base + to_merge
        if to_merge:
            all_x1 = [base.x] + [b.x for b in to_merge]
            all_y1 = [base.y] + [b.y for b in to_merge]
            all_x2 = [base.x2] + [b.x2 for b in to_merge]
            all_y2 = [base.y2] + [b.y2 for b in to_merge]

            nx = min(all_x1)
            ny = min(all_y1)
            nx2 = max(all_x2)
            ny2 = max(all_y2)
            base = BoundingBox(nx, ny, nx2 - nx, ny2 - ny)

        merged.append(base)
        boxes = remaining

    return merged


# -----------------------------
# Render PDF page to image (BGR)
# -----------------------------
def render_page(page, dpi: int = 80) -> np.ndarray:
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


# -----------------------------
# Main processing pipeline per PDF
# -----------------------------
def process_pdf(pdf_path: str, output_dir: str, dpi: int = 80, iou_merge_thresh: float = 0.3,
                draw_thickness: int = 6, draw_color: Tuple[int, int, int] = (255, 0, 0)):
    pdf_path = Path(pdf_path)
    out_dir = Path(output_dir)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    out_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(pdf_path))
    print(f"Processing PDF: {pdf_path.name} ({len(doc)} pages)")

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        print(f"  → Page {page_num}/{len(doc)}")

        page = doc[page_idx]
        image = render_page(page, dpi=dpi)

        # Run the three detectors (they return lists of BoundingBox-like objects)
        boxes_all = []

        try:
            c_boxes = detect_by_contours_visual(image) or []
        except Exception as e:
            print("    Warning: detect_by_contours_visual failed:", e)
            c_boxes = []

        try:
            e_boxes = detect_by_edges_visual(image) or []
        except Exception as e:
            print("    Warning: detect_by_edges_visual failed:", e)
            e_boxes = []

        try:
            col_boxes = detect_by_color_visual(image) or []
        except Exception as e:
            print("    Warning: detect_by_color_visual failed:", e)
            col_boxes = []

        # Normalize / convert to local BoundingBox class and filter with validate_detection
        raw_boxes = []
        for src in (c_boxes, e_boxes, col_boxes):
            for b in src:
                try:
                    nb = BoundingBox.from_any(b)
                except Exception:
                    # skip unconvertible entries
                    continue
                if validate_detection(nb, image.shape):
                    raw_boxes.append(nb)

        print(f"    Raw valid boxes (after validation): {len(raw_boxes)}")

        # Merge overlapping/nearby boxes (IoU-based greedy union)
        merged_boxes = merge_overlapping_boxes(raw_boxes, iou_threshold=iou_merge_thresh)
        print(f"    Merged boxes count: {len(merged_boxes)}")

        # Draw boxes (BLUE BGR (255,0,0), thick)
        out_img = image.copy()
        for mb in merged_boxes:
            x, y, w, h = int(mb.x), int(mb.y), int(mb.w), int(mb.h)
            # blue, thick rectangle
            cv2.rectangle(out_img, (x, y), (x + w, y + h), draw_color, draw_thickness)
            # optional label with size
            label = f"{w}x{h}"
            cv2.putText(out_img, label, (x, max(15, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, draw_color, 2)

        # Save annotated page
        out_path = out_dir / f"page_{page_num:03d}.jpg"
        cv2.imwrite(str(out_path), out_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"    Saved annotated page -> {out_path}")

    doc.close()
    print("All done. Outputs in:", out_dir)


# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pdf_multi_detector_merge.py <input.pdf> <output_dir>")
        sys.exit(1)

    pdf_file = sys.argv[1]
    out_dir = "output"
    # call
    process_pdf(pdf_file, out_dir, dpi=80, iou_merge_thresh=0.3, draw_thickness=6, draw_color=(255, 0, 0))
