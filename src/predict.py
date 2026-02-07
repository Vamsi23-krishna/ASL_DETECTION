import os
import cv2
import numpy as np 
import tensorflow as tf

# Fix path: run from project root, image in same folder as src/
img_path = "../sample.jpg"  # From src/ to project root
if not os.path.exists(img_path):
    print("❌ Put sample.jpg in project root (same level as src/ folder)")
    exit()

model = tf.keras.models.load_model("../models/asl_model.h5")
img = cv2.imread(img_path)
if img is None:
    print("❌ Failed to load image")
    exit()

img = cv2.resize(img, (64, 64))
img = img / 255.0
img = np.expand_dims(img, 0)
pred = model.predict(img, verbose=0)
print(f"Predicted ASL class: {np.argmax(pred)}")
