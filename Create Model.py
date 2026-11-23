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

#Run 'Find Undesired Images.py'
subprocess.run(['python', 'Find Undesired Images.py'])

#Create Model
train_df = pd.read_csv('Train.csv')
validation_df = pd.read_csv('Validation.csv')

class_quantity = 6

base_model = MobileNetV2(input_shape = (224, 224, 3), include_top = False, weights = 'imagenet')
base_model.trainable = False

model = models.Sequential([base_model, layers.GlobalAveragePooling2D(),
layers.Dense(256, activation = 'relu'), layers.Dropout(0.5),
layers.Dense(class_quantity, activation = 'softmax')])

model.compile(optimizer = 'adam', loss = 'sparse_categorical_crossentropy', metrics = ['accuracy'])

train_datagen = image.ImageDataGenerator(rescale = 1.0/255, rotation_range = 20, width_shift_range = 0.2,
height_shift_range = 0.2, horizontal_flip = True, zoom_range = 0.2)

validation_datagen = image.ImageDataGenerator(rescale = 1.0/255)

train_generator = train_datagen.flow_from_dataframe(dataframe = train_df, directory = 'Train',
x_col = 'filename', y_col = 'class', target_size = (224, 224), batch_size = 16, class_mode = 'sparse')

validation_generator = validation_datagen.flow_from_dataframe(dataframe = validation_df,
directory = 'Validation', x_col = 'filename', y_col = 'class', target_size = (224, 224),
batch_size = 16, class_mode = 'sparse')

early_stop = EarlyStopping(monitor = 'val_loss', patience = 5, restore_best_weights = True)

reduce_lr = ReduceLROnPlateau(monitor = 'val_loss', factor = 0.5, patience = 3,
min_lr = 1e-7)

history = model.fit(train_generator, epochs = 30, validation_data = validation_generator,
callbacks = [early_stop, reduce_lr])

base_model.trainable = True

model.compile(optimizer = optimizers.Adam(1e-5), loss = 'sparse_categorical_crossentropy',
metrics = ['accuracy'])

history_fine = model.fit(train_generator, epochs = 20, validation_data = validation_generator,
callbacks=[early_stop, reduce_lr])

loss, accuracy = model.evaluate(validation_generator)
print(f"\nFinal Validation Accuracy: {accuracy:.4f}")
print(f"Final Validation Loss:     {loss:.4f}")

model.save('animal_model.keras')
print("Model saved to animal_model.keras")
