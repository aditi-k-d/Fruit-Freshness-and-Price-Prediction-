import os
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image

IMAGES_DIR = "D:\SY_Sem_3\EDI\data\images" 
LABELS_DIR = "D:\SY_Sem_3\EDI\data\labels"   

# ==========================================
# STEP 1 — LOAD ANNOTATIONS
# ==========================================

records = []

for file in os.listdir(LABELS_DIR):
    if file.endswith(".txt"):
        label_path = os.path.join(LABELS_DIR, file)
        image_name = file.replace(".txt", ".jpg")

        with open(label_path, "r") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()

            if len(parts) == 5:
                class_id, xc, yc, w, h = parts
                records.append([
                    image_name,
                    int(class_id),
                    float(xc),
                    float(yc),
                    float(w),
                    float(h)
                ])

df = pd.DataFrame(records, columns=[
    "image", "class_id", "x_center", "y_center", "bbox_w", "bbox_h"
])

print("\n Dataset loaded")
print("Total annotations:", len(df))
print("Total images:", df['image'].nunique())
print(df.head())

# ==========================================
# STEP 2 — CLASS DISTRIBUTION
# ==========================================

plt.figure(figsize=(6,4))
df['class_id'].value_counts().sort_index().plot(kind='bar')
plt.title("Class Distribution")
plt.xlabel("Class ID")
plt.ylabel("Count")
plt.show()

# ==========================================
# STEP 3 — OBJECTS PER IMAGE
# ==========================================

objects_per_image = df.groupby("image").size()

print("\n Objects per image stats:")
print(objects_per_image.describe())

plt.figure(figsize=(6,4))
objects_per_image.hist(bins=20)
plt.title("Objects per Image")
plt.xlabel("Number of Objects")
plt.ylabel("Frequency")
plt.show()

# ==========================================
# STEP 4 — BOUNDING BOX SIZE ANALYSIS
# ==========================================

plt.figure(figsize=(6,4))
plt.hist(df['bbox_w'], bins=30)
plt.title("Bounding Box Width Distribution")
plt.xlabel("Width (normalized)")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(6,4))
plt.hist(df['bbox_h'], bins=30)
plt.title("Bounding Box Height Distribution")
plt.xlabel("Height (normalized)")
plt.ylabel("Count")
plt.show()

# ==========================================
# STEP 5 — IMAGE SIZE ANALYSIS
# ==========================================

widths = []
heights = []

for img_file in os.listdir(IMAGES_DIR):
    img_path = os.path.join(IMAGES_DIR, img_file)
    try:
        img = Image.open(img_path)
        w, h = img.size
        widths.append(w)
        heights.append(h)
    except:
        pass

print("\n Image size stats:")
print("Min width:", min(widths))
print("Max width:", max(widths))
print("Min height:", min(heights))
print("Max height:", max(heights))

plt.figure(figsize=(6,4))
plt.hist(widths, bins=30)
plt.title("Image Width Distribution")
plt.show()

plt.figure(figsize=(6,4))
plt.hist(heights, bins=30)
plt.title("Image Height Distribution")
plt.show()

# ==========================================
# STEP 6 — VISUALIZE RANDOM BOUNDING BOXES
# ==========================================

def show_random_bbox(n=6):
    unique_images = df['image'].unique()
    samples = random.sample(list(unique_images), min(n, len(unique_images)))

    plt.figure(figsize=(12,8))

    for i, img_name in enumerate(samples):
        img_path = os.path.join(IMAGES_DIR, img_name)
        label_path = os.path.join(LABELS_DIR, img_name.replace(".jpg", ".txt"))

        img = cv2.imread(img_path)
        if img is None:
            continue

        h_img, w_img, _ = img.shape

        with open(label_path) as f:
            for line in f:
                class_id, xc, yc, w, h = map(float, line.split())

                # YOLO → pixel conversion
                x1 = int((xc - w/2) * w_img)
                y1 = int((yc - h/2) * h_img)
                x2 = int((xc + w/2) * w_img)
                y2 = int((yc + h/2) * h_img)

                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"{int(class_id)}",
                            (x1, y1-5),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0,255,0), 2)

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.subplot(2, 3, i+1)
        plt.imshow(img)
        plt.title(img_name)
        plt.axis("off")

    plt.tight_layout()
    plt.show()

print("\n Showing random bounding boxes...")
show_random_bbox()

# ==========================================
# STEP 7 — CHECK EMPTY LABEL FILES
# ==========================================

empty_files = []

for file in os.listdir(LABELS_DIR):
    path = os.path.join(LABELS_DIR, file)
    if os.path.getsize(path) == 0:
        empty_files.append(file)

print("\n⚠ Empty label files:", len(empty_files))

# ==========================================
# STEP 8 — DETECT VERY SMALL BOXES
# ==========================================

small_boxes = df[(df['bbox_w'] < 0.02) | (df['bbox_h'] < 0.02)]
print("⚠ Very small boxes:", len(small_boxes))

print("\n EDA completed successfully!")

print(df['class_id'].value_counts().sort_index())

