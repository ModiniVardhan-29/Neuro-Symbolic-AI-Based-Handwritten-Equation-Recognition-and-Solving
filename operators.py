import cv2
import numpy as np
import os
import random

random.seed(42)

os.makedirs("data/operators/plus", exist_ok=True)
os.makedirs("data/operators/minus", exist_ok=True)

for symbol in ["plus", "minus"]:

    for i in range(6000):

        # Create a black background
        image = np.zeros((28, 28), dtype=np.uint8)

        # Random position, size and thickness
        x = random.randint(11, 17)
        y = random.randint(11, 17)
        length = random.randint(6, 10)
        thickness = random.randint(1, 3)

        # Draw horizontal line
        cv2.line(
            image,
            (x - length, y),
            (x + length, y),
            255,
            thickness
        )

        # Draw vertical line for addition
        if symbol == "plus":
            cv2.line(
                image,
                (x, y - length),
                (x, y + length),
                255,
                thickness
            )

        # Apply random rotation
        angle = random.randint(-15, 15)

        matrix = cv2.getRotationMatrix2D(
            (14, 14), angle, 1
        )

        image = cv2.warpAffine(
            image, matrix, (28, 28)
        )

        # Save generated image
        cv2.imwrite(
            f"data/operators/{symbol}/{i}.png",
            image
        )

    print(f"Generated 6000 images for {symbol}")

print("Operator dataset created successfully!")