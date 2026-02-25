import os
import cv2
import json
import numpy as np
from tqdm import tqdm
from landmark_extractor import HandLandmarkExtractor

np.random.seed(42)

DATASET_DIR = "new dataset"
OUTPUT_DIR = "output_static_v6"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_dataset():
    extractor = HandLandmarkExtractor()

    X, y = [], []
    label_map = {}

    classes = sorted(
        [d for d in os.listdir(DATASET_DIR)
         if os.path.isdir(os.path.join(DATASET_DIR, d))]
    )

    print(f"Found {len(classes)} classes")

    for idx, class_name in enumerate(classes):
        label_map[idx] = class_name
        class_path = os.path.join(DATASET_DIR, class_name)

        images = [
            f for f in os.listdir(class_path)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))
        ]

        valid = 0

        for img_name in tqdm(images):
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue

            features = extractor.extract(img)
            if features.shape[0] != 158:
                continue

            X.append(features)
            y.append(idx)
            valid += 1

        print(f"{class_name}: {valid} samples")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]

    np.save(os.path.join(OUTPUT_DIR, "X.npy"), X)
    np.save(os.path.join(OUTPUT_DIR, "y.npy"), y)

    with open(os.path.join(OUTPUT_DIR, "labels.json"), "w") as f:
        json.dump(label_map, f, indent=2)

    print("Dataset ready:", X.shape)


if __name__ == "__main__":
    build_dataset()