import os
import json
import numpy as np

DATA_DIR = "output_static_v6"  # change if needed
OUTPUT_DIR = "public/model"    # your Next.js public folder

os.makedirs(OUTPUT_DIR, exist_ok=True)


def convert_npy_to_json(npy_path, json_path):
    array = np.load(npy_path)

    # Ensure float precision is preserved properly
    array_list = array.astype(float).tolist()

    with open(json_path, "w") as f:
        json.dump(array_list, f)

    print(f"✅ Converted: {npy_path} → {json_path}")
    print(f"   Shape: {array.shape}")


def main():
    mean_npy = os.path.join(DATA_DIR, "mean.npy")
    std_npy = os.path.join(DATA_DIR, "std.npy")

    mean_json = os.path.join(OUTPUT_DIR, "mean.json")
    std_json = os.path.join(OUTPUT_DIR, "std.json")

    convert_npy_to_json(mean_npy, mean_json)
    convert_npy_to_json(std_npy, std_json)

    print("\n🎉 Conversion complete.")


if __name__ == "__main__":
    main()