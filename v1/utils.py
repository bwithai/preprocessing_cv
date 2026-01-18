# Updated filters
import cv2

MIN_AD_AREA = 2000           # stricter min pixel area
MIN_AD_WIDTH = 50
MIN_AD_HEIGHT = 50
MAX_ASPECT_RATIO = 4.0       # restrict aspect ratio range
MIN_AREA_RATIO = 0.0005      # e.g., 0.05% of image area

def validate_detection(box, image_shape,
                       min_area=MIN_AD_AREA,
                       min_width=MIN_AD_WIDTH,
                       min_height=MIN_AD_HEIGHT,
                       max_aspect_ratio=MAX_ASPECT_RATIO,
                       min_area_ratio=MIN_AREA_RATIO,
                       confidence=None,
                       min_confidence=0.3):
    """
    Enhanced validation to reduce spurious, tiny detections.

    Args:
        box: bounding box with .x, .y, .w, .h attributes
        image_shape: tuple (height, width) of the image
        min_area: minimum absolute pixel area
        min_width: minimum width in pixels
        min_height: minimum height in pixels
        max_aspect_ratio: maximum allowed aspect ratio
        min_area_ratio: minimum relative area compared to image
        confidence: (optional) model confidence score
        min_confidence: minimum confidence threshold

    Returns:
        bool: True if box is considered valid
    """

    width, height = box.w, box.h

    # Basic size
    if width < min_width or height < min_height:
        return False

    # Absolute area
    area = width * height
    if area < min_area:
        return False

    # Relative area: helps reject very small boxes proportional to image size
    img_h, img_w = image_shape[:2]
    relative_area = area / (img_h * img_w)
    if relative_area < min_area_ratio:
        return False

    # Aspect ratio check
    # Using max(w/h, h/w) yields ratio >= 1
    aspect_ratio = max(width / height, height / width)
    if aspect_ratio > max_aspect_ratio:
        return False

    # Confidence (if your detector provides it)
    if confidence is not None and confidence < min_confidence:
        return False

    return True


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