import cv2
import numpy as np
from dataclasses import dataclass

# -----------------------------
# Data structure
# -----------------------------
@dataclass
class BoundingBox:
    x: int
    y: int
    w: int
    h: int


# -----------------------------
# Visualization helper
# -----------------------------
def show_step(title, image):
    cv2.imshow(title, image)
    cv2.waitKey(0)
    cv2.destroyWindow(title)


# -----------------------------
# Edge-based detection with visualization
# -----------------------------
def detect_by_edges_visual(image: np.ndarray) -> list[BoundingBox]:
    boxes = []

    # 1. Original image
    show_step("Original Image", image)

    # 2. Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    show_step("Grayscale Image", gray)

    # 3. Canny edge detection
    edges = cv2.Canny(gray, 50, 150)
    show_step("Canny Edges", edges)

    # 4. Morphological kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel_vis = (kernel * 255).astype(np.uint8)
    show_step("Morphological Kernel (3x3)", kernel_vis)

    # 5. Dilate edges
    edges_dilated = cv2.dilate(edges, kernel, iterations=2)
    show_step("Dilated Edges", edges_dilated)

    # 6. Find contours
    contours, _ = cv2.findContours(
        edges_dilated,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contour_vis = image.copy()
    cv2.drawContours(contour_vis, contours, -1, (0, 255, 0), 2)
    show_step(f"Detected Contours ({len(contours)})", contour_vis)

    # 7. Polygon approximation & filtering
    final_vis = image.copy()

    for contour in contours:
        # Approximate contour to polygon
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # Bounding box
        x, y, w, h = cv2.boundingRect(contour)

        # Debug: show polygon corners
        debug_poly = image.copy()
        cv2.drawContours(debug_poly, [approx], -1, (0, 0, 255), 2)
        cv2.rectangle(debug_poly, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(
            debug_poly,
            f"Corners: {len(approx)}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )
        show_step("Polygon Approximation", debug_poly)

        # Accept roughly rectangular shapes
        if 4 <= len(approx) <= 8:
            boxes.append(BoundingBox(x, y, w, h))
            cv2.rectangle(final_vis, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # 8. Final result
    show_step(f"Final Bounding Boxes ({len(boxes)})", final_vis)

    return boxes


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    image_path = "../images/img.png"  # <-- change this
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError("Could not load image.")

    boxes = detect_by_edges_visual(image)

    print("Detected Bounding Boxes:")
    for box in boxes:
        print(box)
