import cv2
import numpy as np
from dataclasses import dataclass


# -----------------------------
# Data structure for bounding box
# -----------------------------
@dataclass
class BoundingBox:
    x: int
    y: int
    w: int
    h: int


# -----------------------------
# Utility function to show images step-by-step
# -----------------------------
# def show_step(title, image, wait_for_close=True):
#     """
#     Displays an image and pauses execution until the window is closed.
#     """
#     cv2.imshow(title, image)
#     cv2.waitKey(0)
#     cv2.destroyWindow(title)


def show_step(title, image, wait_for_close=True, win_size=(800, 600)):
    """
    Displays an image in a fixed-size window.
    """
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, win_size[0], win_size[1])

    cv2.imshow(title, image)

    if wait_for_close:
        cv2.waitKey(0)
        cv2.destroyWindow(title)


# -----------------------------
# Detection function with visualization
# -----------------------------
def detect_by_contours_visual(image: np.ndarray) -> list[BoundingBox]:
    boxes = []

    # 1. Show original image
    # show_step("Original Image", image)

    # 2. Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # show_step("Grayscale Image", gray)

    # 3. Adaptive thresholding
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2
    )
    # show_step("Adaptive Threshold (Binary)", binary)

    # 4. Morphological kernel (visualized)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    kernel_vis = (kernel * 255).astype(np.uint8)
    # show_step("Morphological Kernel (5x5)", kernel_vis)

    # 5. Dilation
    dilated = cv2.dilate(binary, kernel, iterations=2)
    # show_step("Dilated Image", dilated)

    # 6. Find contours
    contours, _ = cv2.findContours(
        dilated,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Draw all contours for visualization
    contour_vis = image.copy()
    cv2.drawContours(contour_vis, contours, -1, (0, 255, 0), 2)
    # show_step(f"Detected Contours ({len(contours)})", contour_vis)

    # 7. Filter contours & draw bounding boxes
    final_vis = image.copy()

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        contour_area = cv2.contourArea(contour)
        rect_area = w * h

        if rect_area == 0:
            continue

        rectangularity = contour_area / rect_area

        if rectangularity < 0.78:
            continue

        # Show individual contour analysis (optional deep debug)
        # contour_debug = image.copy()
        # cv2.rectangle(contour_debug, (x, y), (x + w, y + h), (0, 0, 255), 2)
        # cv2.putText(
        #     contour_debug,
        #     f"Rectangularity: {rectangularity:.2f}",
        #     (x, max(y - 10, 20)),
        #     cv2.FONT_HERSHEY_SIMPLEX,
        #     0.6,
        #     (0, 0, 255),
        #     2
        # )
        # show_step("Contour Analysis", contour_debug)

        if rectangularity > 0.78:
            boxes.append(BoundingBox(x, y, w, h))
            cv2.rectangle(final_vis, (x, y), (x + w, y + h), (255, 0, 0), 2)

    # 8. Final detections
    # show_step(f"Final Bounding Boxes ({len(boxes)})", final_vis)

    return boxes

# -----------------------------
# Main execution
# -----------------------------
# if __name__ == "__main__":
#     # image_path = "../img.png"  # <-- replace with your image path
#     image_path = "../output/page_050.jpg"  # <-- replace with your image path
#     image = cv2.imread(image_path)
#
#     if image is None:
#         raise FileNotFoundError("Could not load image. Check path.")
#
#     boxes = detect_by_contours_visual(image)
#
#
#
#     print("Detected Bounding Boxes:")
#     for box in boxes:
#         print(box)
