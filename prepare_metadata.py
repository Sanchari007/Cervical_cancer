import os
import csv

# Correct base path
BASE_DIR = "data/Herlev/herlev"
OUTPUT_CSV = "data/Herlev/metadata.csv"

# Class mapping (publication-consistent order)
CLASS_MAP = {
    "normal_superficiel": 0,
    "normal_intermediate": 1,
    "normal_columnar": 2,
    "light_dysplastic": 3,
    "moderate_dysplastic": 4,
    "severe_dysplastic": 5
}

rows = []

for class_name, class_id in CLASS_MAP.items():
    class_dir = os.path.join(BASE_DIR, class_name)
    if not os.path.isdir(class_dir):
        print(f"Skipping missing folder: {class_dir}")
        continue

    for fname in os.listdir(class_dir):
        if fname.lower().endswith((".bmp", ".png", ".jpg", ".jpeg")):
            img_path = os.path.join(class_dir, fname)
            rows.append([img_path, class_id, class_name])

# Write CSV
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "label", "class_name"])
    writer.writerows(rows)

print(f"Metadata written: {len(rows)} samples")
