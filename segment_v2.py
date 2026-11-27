import cv2
import numpy as np

# Load preprocessed image
image = cv2.imread("processed.png", 0)

if image is None:
    print("Processed image not found.")
    exit()

# Invert image
binary = cv2.bitwise_not(image)

height, width = binary.shape

# Detect connected components
num_labels, labels, stats, _ = (
    cv2.connectedComponentsWithStats(binary, connectivity=8)
)

clean = np.zeros_like(binary)

# Remove unwanted background components
for i in range(1, num_labels):

    x, y, w, h, area = stats[i]

    if area < 10:
        continue

    if x <= 2 or y <= 2:
        continue

    if x + w >= width - 2 or y + h >= height - 2:
        continue

    if h > height * 0.85:
        continue

    clean[labels == i] = 255

# Vertical projection
projection = np.any(clean > 0, axis=0)

# Identify character regions
regions = []
start = None

for x in range(width):

    if projection[x] and start is None:
        start = x

    elif not projection[x] and start is not None:
        regions.append((start, x))
        start = None

if start is not None:
    regions.append((start, width))

# Merge very small gaps between strokes
merged = []

for x1, x2 in regions:

    if merged and x1 - merged[-1][1] <= 2:
        merged[-1] = (merged[-1][0], x2)

    else:
        merged.append((x1, x2))

# Display segmented characters
output = cv2.cvtColor(
    cv2.bitwise_not(clean),
    cv2.COLOR_GRAY2BGR
)

count = 0

for x1, x2 in merged:

    region = clean[:, x1:x2]

    points = cv2.findNonZero(region)

    if points is None:
        continue

    x, y, w, h = cv2.boundingRect(points)

    character = region[y:y+h, x:x+w]

    if cv2.countNonZero(character) < 30:
        continue

    cv2.rectangle(
        output,
        (x1+x, y),
        (x1+x+w, y+h),
        (0, 255, 0),
        2
    )

    cv2.imwrite(
        f"linear_character_{count}.png",
        character
    )

    count += 1

print("Characters detected:", count)

cv2.imshow("Clean Image", cv2.bitwise_not(clean))
cv2.imshow("Improved Segmentation", output)

cv2.waitKey(0)
cv2.destroyAllWindows()