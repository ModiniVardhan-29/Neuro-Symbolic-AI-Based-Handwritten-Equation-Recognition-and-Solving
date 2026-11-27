
import cv2
import numpy as np

# 1. Load original image
image = cv2.imread("equation.png")

if image is None:
    raise FileNotFoundError("equation.png not found")

# 2. Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 3. Estimate background illumination
background = cv2.GaussianBlur(
    gray, (0, 0), 15
)

# 4. Remove uneven lighting and shadows
normalized = cv2.divide(
    gray,
    np.maximum(background, 1),
    scale=255
)

# 5. Extract handwritten strokes
_, binary = cv2.threshold(
    normalized,
    230,
    255,
    cv2.THRESH_BINARY_INV
)

# 6. Reconnect broken strokes
kernel = np.ones((3, 3), np.uint8)

binary = cv2.morphologyEx(
    binary,
    cv2.MORPH_CLOSE,
    kernel,
    iterations=1
)

# 7. Remove unwanted background components
height, width = binary.shape

n, labels, stats, _ = cv2.connectedComponentsWithStats(
    binary,
    connectivity=8
)

clean = np.zeros_like(binary)

for i in range(1, n):

    x, y, w, h, area = stats[i]

    # Remove small noise
    if area < 20:
        continue

    # Remove paper boundaries
    if x <= 3 or y <= 3:
        continue

    if x + w >= width - 3:
        continue

    if y + h >= height - 3:
        continue

    # Remove long background lines
    if h > height * 0.85:
        continue

    if w > width * 0.50:
        continue

    clean[labels == i] = 255

# 8. Convert to black writing on white background
processed = cv2.bitwise_not(clean)

# 9. Save processed image
cv2.imwrite("processed.png", processed)

print("Shadow removal completed!")
print("Character preprocessing completed!")
print("Saved as processed.png")

# 10. Display results
cv2.imshow("Original Image", image)
cv2.imshow("Shadow Removed", normalized)
cv2.imshow("Improved Processed Image", processed)

cv2.waitKey(0)
cv2.destroyAllWindows()
