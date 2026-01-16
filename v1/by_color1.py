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
# Step-by-step visualization helper
# -----------------------------
def show_step(title, image):
    cv2.imshow(title, image)
    cv2.waitKey(0)
    cv2.destroyWindow(title)


# -----------------------------
# Color-based detection with visualization
# -----------------------------
def detect_by_color_visual(image: np.ndarray) -> list[BoundingBox]:
    boxes = []

    # 1. Original image
    show_step("Original Image", image)

    # 2. Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Split channels for understanding
    h, s, v = cv2.split(hsv)
    show_step("HSV - Hue Channel", h)
    show_step("HSV - Saturation Channel", s)
    show_step("HSV - Value Channel", v)

    # 3. Light background color range
    lower_light = np.array([0, 0, 200])
    upper_light = np.array([180, 50, 255])

    # 4. Mask for light regions
    mask_light = cv2.inRange(hsv, lower_light, upper_light)
    show_step("Mask - Light Background Regions", mask_light)

    # 5. Invert mask to get colored regions
    mask_inv = cv2.bitwise_not(mask_light)
    show_step("Inverted Mask (Colored Regions)", mask_inv)

    # 6. Morphological kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
    kernel_vis = (kernel * 255).astype(np.uint8)
    show_step("Morphological Kernel (10x10)", kernel_vis)

    # 7. Morphological CLOSE (fill gaps)
    mask_close = cv2.morphologyEx(mask_inv, cv2.MORPH_CLOSE, kernel)
    show_step("Mask after MORPH_CLOSE", mask_close)

    # 8. Morphological OPEN (remove noise)
    mask_clean = cv2.morphologyEx(mask_close, cv2.MORPH_OPEN, kernel)
    show_step("Mask after MORPH_OPEN", mask_clean)

    # 9. Find contours
    contours, _ = cv2.findContours(
        mask_clean,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contour_vis = image.copy()
    cv2.drawContours(contour_vis, contours, -1, (0, 255, 0), 2)
    show_step(f"Detected Contours ({len(contours)})", contour_vis)

    # 10. Bounding boxes visualization
    final_vis = image.copy()

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        boxes.append(BoundingBox(x, y, w, h))

        # Draw box
        cv2.rectangle(final_vis, (x, y), (x + w, y + h), (255, 0, 0), 2)

        # Optional per-box debug view
        debug_box = image.copy()
        cv2.rectangle(debug_box, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(
            debug_box,
            f"W:{w} H:{h}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )
        show_step("Bounding Box Analysis", debug_box)

    # 11. Final result
    show_step(f"Final Detected Regions ({len(boxes)})", final_vis)

    return boxes


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    image_path = "../images/img.png"  # <-- change this
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError("Image not found or unable to load.")

    boxes = detect_by_color_visual(image)

    print("Detected Bounding Boxes:")
    for box in boxes:
        print(box)
