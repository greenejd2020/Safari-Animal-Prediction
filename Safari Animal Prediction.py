#Import Libraries
import os
import csv
import numpy as np
import pandas as pd
from PIL import Image
import subprocess
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing import image

#Run 'Create Model.py'
subprocess.run(['python', 'Create Model.py'])

#Load The Model
model = models.load_model('animal_model.keras')

#Create A List Of Animals
class_names = ['cheetah', 'fox', 'hyena', 'lion', 'tiger', 'wolf']

#class = {v: k for k, v in train_generator.class_indices.items()}


#Create A Function That Predicts The Animal
def predict_animal(image_path):
    img = image.load_img(image_path, target_size = (224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]

    print(f"Predicted: {class_names[predicted_class]}")
    print(f"Confidence: {confidence:.2%}")

#Predict The Animal
predict_animal('Tiger.png')