import cv2

# Access laptop camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Request higher camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Unable to access camera.")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame.")
        break

    # Get frame dimensions
    h, w = frame.shape[:2]

    # Define equation alignment box
    x1 = int(w * 0.30)
    y1 = int(h * 0.40)
    x2 = int(w * 0.70)
    y2 = int(h * 0.60)

    # Create preview
    preview = frame.copy()

    # Draw green rectangle
    cv2.rectangle(
        preview, (x1, y1), (x2, y2),
        (0, 255, 0), 2
    )

    # Display instructions
    cv2.putText(
        preview,
        "Place equation inside the green box",
        (x1, y1 - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 0), 2
    )

    cv2.putText(
        preview,
        "Press C to capture | Q to quit",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 0), 2
    )

    cv2.imshow("AI Equation Solver", preview)

    key = cv2.waitKey(1) & 0xFF

    # Capture equation
    if key == ord('c'):

        equation = frame[y1:y2, x1:x2]

        cv2.imwrite("equation.png", equation)

        cv2.imshow("Captured Equation", equation)

        print("Equation captured successfully!")

    # Close camera
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()