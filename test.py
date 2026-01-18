import cv2

# Read the image
image = cv2.imread("images/page_026.jpg")

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Convert to pure black & white using thresholding
_, bw = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

# Save result
cv2.imwrite("output_bw.jpg", gray)

# Show image (optional)
cv2.imshow("Black & White", bw)
cv2.waitKey(0)
cv2.destroyAllWindows()
