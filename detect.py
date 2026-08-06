import cv2
import numpy as np
import tensorflow as tf
from playsound import playsound
import threading
from utils import preprocess_image  # keep your existing preprocessing function

# Load trained model
model = tf.keras.models.load_model("animal_detector_model.h5")

# Globals
buzzer_on = False
CONFIDENCE_THRESHOLD = 0.7  # only trigger if model is confident

# Determine class indices
# Adjust logic if needed
class_indices = {'animal': 1, 'no_animal': 0}  # default
try:
    # If you have train_generator saved or can reload for indices
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    datagen = ImageDataGenerator(rescale=1./255)
    generator = datagen.flow_from_directory('dataset/train', batch_size=1, class_mode='binary')
    class_indices = generator.class_indices
except:
    pass

animal_label = 'animal'
no_animal_label = 'no_animal'

# Swap if indices reversed
if class_indices[animal_label] == 0:
    print("Class indices reversed, adjusting detection logic.")
    reverse_logic = True
else:
    reverse_logic = False

def play_buzzer():
    global buzzer_on
    if not buzzer_on:
        buzzer_on = True
        playsound('assets/buzzer.mp3')
        buzzer_on = False

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame
    img = preprocess_image(frame)  # must resize and normalize as during training

    # Model prediction
    prediction = model.predict(img)[0][0]

    # Handle swapped labels
    if reverse_logic:
        prediction = 1 - prediction

    # Detection with confidence threshold
    if prediction > CONFIDENCE_THRESHOLD:
        cv2.putText(frame, "Animal Detected", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        threading.Thread(target=play_buzzer).start()
    else:
        cv2.putText(frame, "No Animal", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Animal Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
