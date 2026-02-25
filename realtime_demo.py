import cv2
import time
import numpy as np
from collections import deque, Counter

from landmark_extractor import HandLandmarkExtractor
from onnx_infer import SignONNX


# ----------------------------
# Configuration
# ----------------------------

MODEL_PATH = "output_static_v6/model/sign_model.onnx"
LABELS_PATH = "output_static_v6/labels.json"
MEAN_PATH = "output_static_v6/mean.npy"
STD_PATH = "output_static_v6/std.npy"

SMOOTHING_WINDOW = 15          # number of frames to smooth
CONFIDENCE_THRESHOLD = 0.6     # prediction confidence
STABLE_COUNT_REQUIRED = 8      # minimum consistent frames to confirm word
DISPLAY_TOPK = 3

# ----------------------------
# Initialize
# ----------------------------

extractor = HandLandmarkExtractor(static_image_mode=False)

model = SignONNX(
    MODEL_PATH,
    LABELS_PATH,
    MEAN_PATH,
    STD_PATH
)

prediction_buffer = deque(maxlen=SMOOTHING_WINDOW)
confidence_buffer = deque(maxlen=SMOOTHING_WINDOW)

last_output = ""
cooldown_timer = 0
COOLDOWN_FRAMES = 20


# ----------------------------
# Start Webcam
# ----------------------------

cap = cv2.VideoCapture(0)

print("Starting realtime sign recognition...")
print("Press Q to quit.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    features = extractor.extract(frame)
    print("PY first 20:", features[:20])

    label, confidence, topk = model.predict(
        features,
        threshold=CONFIDENCE_THRESHOLD,
        top_k=DISPLAY_TOPK
    )

    prediction_buffer.append(label)
    confidence_buffer.append(confidence)

    # ----------------------------
    # Temporal Smoothing
    # ----------------------------

    stable_label = "Unknown"
    if len(prediction_buffer) == SMOOTHING_WINDOW:
        most_common_label, count = Counter(prediction_buffer).most_common(1)[0]

        if count >= STABLE_COUNT_REQUIRED:
            stable_label = most_common_label

    # ----------------------------
    # Cooldown to prevent flicker
    # ----------------------------

    if cooldown_timer > 0:
        cooldown_timer -= 1
    else:
        if stable_label != "Unknown" and stable_label != last_output:
            last_output = stable_label
            cooldown_timer = COOLDOWN_FRAMES

    # ----------------------------
    # Display
    # ----------------------------

    cv2.putText(
        frame,
        f"Stable: {last_output}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Current: {label} ({confidence:.2f})",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    y_offset = 120
    for lbl, conf in topk:
        cv2.putText(
            frame,
            f"{lbl}: {conf:.2f}",
            (20, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1
        )
        y_offset += 25

    cv2.imshow("Sign Language Realtime", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()