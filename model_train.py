import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import create_model

# Image size and paths
IMAGE_SIZE = (200, 200)
BATCH_SIZE = 16
TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2  # 20% of training data used for validation
)
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)
# Create and train model
model = create_model(input_shape=(200, 200, 3))
history = model.fit(train_generator,
                    validation_data=val_generator,
                    epochs=15)

# Save trained model
model.save("animal_detector_model.h5")
print("Model training completed and saved as animal_detector_model.h5")
