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

#Run 'CSV Creation.py'
subprocess.run(['python', 'CSV Creation.py'])

#Build dataframes
train_df = pd.read_csv('Train.csv')
validation_df = pd.read_csv('Validation.csv')

#Find Bad Images
def find_undesired_images(df, directory):
    indices = []
    for idx, row in df.iterrows():
        filepath = os.path.join(directory, row['filename'])
        try:
            with Image.open(filepath) as img:
                img.verify()
        except Exception as e:
            print(f"BAD: {filepath} — {e}")
            indices.append(idx)

    if indices:
        print(f"\nRemoving {len(indices)} file(s)...")
        df.drop(indices, inplace=True)
        csv_name = 'train.csv' if directory == 'Train' else 'Validation.csv'
        df.to_csv(csv_name, index=False)
        print(f"Saved cleaned {csv_name}")
    else:
        print(f"All files in {directory} are valid.")
    return df

train_df = find_undesired_images(train_df, 'Train')
val_df = find_undesired_images(validation_df, 'Validation')
