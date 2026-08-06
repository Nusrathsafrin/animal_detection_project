import os
import cv2
import numpy as np

def preprocess_image(frame, size=(200, 200)):
    img = cv2.resize(frame, size)
    img = img / 255.0
    img = img.reshape(1, size[0], size[1], 3)
    return img

def load_images_from_folder(folder, size=(200,200)):
    images = []
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        img = cv2.imread(path)
        if img is not None:
            img = cv2.resize(img, size)
            images.append(img)
    return np.array(images)
