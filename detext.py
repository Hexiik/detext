import cv2
from ultralytics import YOLO

# ==========================================
# LOAD MODEL
# ==========================================

model = YOLO("yolov8n.pt")

# ==========================================
# CAMERA
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found")
    exit()

# ==========================================
# COLORS
# ==========================================

CYAN = (255, 255, 0)

# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # ==========================================
    # OBJECT DETECTION
    # ==========================================

    results = model(frame, stream=True)

    for result in results:

        for box in result.boxes:

            confidence = float(box.conf[0])

            if confidence < 0.5:
                continue

            x1, y1, x2, y2 = box.xyxy[0]

            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)

            class_id = int(box.cls[0])

            label = model.names[class_id]

            # ==========================================
            # REDACT PEOPLE
            # ==========================================

            if label == "person":

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 0),
                    -1
                )

                continue

            # ==========================================
            # NORMAL OBJECTS
            # ==========================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                CYAN,
                2
            )

    # ==========================================
    # SHOW WINDOW
    # ==========================================

    cv2.imshow(
        "Detection",
        frame
    )

    # ==========================================
    # EXIT
    # ==========================================

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==========================================
# CLEANUP
# ==========================================

cap.release()
cv2.destroyAllWindows()