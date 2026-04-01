import tensorflow as tf
import numpy as np
import cv2

model = tf.keras.models.load_model("../model/plant_model.h5")

img = cv2.imread("test.jpg")
img = cv2.resize(img, (224,224))
img = img / 255.0
img = np.expand_dims(img, axis=0)

prediction = model.predict(img)
class_index = np.argmax(prediction)

print("Predicted Class:", class_index)
print("Confidence:", np.max(prediction))