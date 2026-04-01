import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

model = tf.keras.models.load_model("../model/plant_model.h5")

def get_gradcam(img_array):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.layers[-3].output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, np.argmax(predictions[0])]

    grads = tape.gradient(loss, conv_outputs)

    weights = tf.reduce_mean(grads, axis=(0,1,2))
    cam = np.zeros(conv_outputs.shape[1:3], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * conv_outputs[0,:,:,i]

    cam = np.maximum(cam, 0)
    cam = cam / cam.max()

    return cam

img = cv2.imread("test.jpg")
img_resized = cv2.resize(img, (224,224)) / 255.0
img_array = np.expand_dims(img_resized, axis=0)

cam = get_gradcam(img_array)

heatmap = cv2.resize(cam, (img.shape[1], img.shape[0]))
heatmap = np.uint8(255 * heatmap)

heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

superimposed = heatmap * 0.4 + img

plt.imshow(superimposed.astype("uint8"))
plt.axis("off")
plt.show()