import cv2

# Load preprocessed image
image = cv2.imread("processed.png", 0)

if image is None:
    print("Processed image not found.")
    exit()

# Convert characters to white and background to black
binary = cv2.bitwise_not(image)

# Detect connected components
num_labels, labels, stats, centroids = (
    cv2.connectedComponentsWithStats(binary, connectivity=8)
)

height, width = binary.shape
characters = []

for i in range(1, num_labels):

    x, y, w, h, area = stats[i]

    # Remove small noise
    if area < 30:
        continue

    # Remove objects touching image boundaries
    if x <= 2 or y <= 2:
        continue

    if x + w >= width - 2 or y + h >= height - 2:
        continue

    # Remove excessively large objects
    if h > height * 0.85:
        continue

    # Store valid character positions
    characters.append((x, y, w, h))

# Arrange characters from left to right
characters.sort(key=lambda box: box[0])

output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

for i, (x, y, w, h) in enumerate(characters):

    character = binary[y:y+h, x:x+w]

    # Save individual characters
    cv2.imwrite(f"character_{i}.png", character)

    # Draw bounding box
    cv2.rectangle(
        output, (x, y), (x+w, y+h),
        (0, 255, 0), 2
    )

    cv2.imshow(f"Character {i}", character)

print("Number of characters detected:", len(characters))

cv2.imshow("Character Segmentation", output)

cv2.waitKey(0)
cv2.destroyAllWindows()