# Link To Dataset: https://www.kaggle.com/datasets/anshulmehtakaggl/wildlife-animals-images

#Import Libraries
import os
import csv
import pandas as pd
from PIL import Image
import subprocess
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing import image

#Create CSV Files
folder_path = "Train"
csv_path = "Train.csv"

rows = []
for filename in sorted(os.listdir(folder_path)):
    if filename.lower().endswith(".png"):
        # Take everything before the first space
        class_name = filename.split(" ")[0]
        rows.append([filename, class_name])

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "class"])
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to {csv_path}")

folder_path = "Validation"
csv_path = "Validation.csv"

rows = []
for filename in sorted(os.listdir(folder_path)):
    if filename.lower().endswith(".png"):
        # Take everything before the first space
        class_name = filename.split(" ")[0]
        rows.append([filename, class_name])

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "class"])
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to {csv_path}")