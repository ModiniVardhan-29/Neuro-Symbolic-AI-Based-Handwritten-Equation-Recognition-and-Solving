import cv2
import numpy as np
import os
import random

random.seed(42)

os.makedirs("data/equal", exist_ok=True)

for i in range(6000):

    # Create black background
    image = np.zeros((28, 28), dtype=np.uint8)

    # Random variations
    x = random.randint(12, 16)
    y = random.randint(12, 16)

    length = random.randint(7, 10)
    gap = random.randint(3, 5)
    thickness = random.randint(1, 3)

    # Draw upper horizontal line
    cv2.line(
        image,
        (x-length, y-gap),
        (x+length, y-gap),
        255, thickness
    )

    # Draw lower horizontal line
    cv2.line(
        image,
        (x-length, y+gap),
        (x+length, y+gap),
        255, thickness
    )

    # Apply random rotation
    angle = random.randint(-12, 12)

    matrix = cv2.getRotationMatrix2D(
        (14, 14), angle, 1
    )

    image = cv2.warpAffine(
        image, matrix, (28, 28)
    )

    # Save image
    cv2.imwrite(f"data/equal/{i}.png", image)

print("Generated 6000 equal sign images")
print("Dataset created successfully!")