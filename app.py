import tkinter as tk
import threading
import cv2
import numpy as np
import tensorflow as tf
from playsound import playsound
from utils import preprocess_image

# Load trained model
model = tf.keras.models.load_model("animal_detector_model.h5")

# Globals
buzzer_on = False
cap = None
running = False
CONFIDENCE_THRESHOLD = 0.7  # increase threshold for reliable detection

# Determine class indices
class_indices = {'animal': 1, 'no_animal': 0}  # default
try:
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    datagen = ImageDataGenerator(rescale=1./255)
    generator = datagen.flow_from_directory('dataset/train', batch_size=1, class_mode='binary')
    class_indices = generator.class_indices
except:
    pass

animal_label = 'animal'
no_animal_label = 'no_animal'

# Swap logic if indices reversed
if class_indices[animal_label] == 0:
    reverse_logic = True
else:
    reverse_logic = False

# Buzzer function
def play_buzzer():
    global buzzer_on
    if not buzzer_on:
        buzzer_on = True
        playsound('assets/buzzer.mp3')
        buzzer_on = False

# Detection function
def detect_animals():
    global cap, running
    cap = cv2.VideoCapture(0)
    running = True

    while running:
        ret, frame = cap.read()
        if not ret:
            break

        img = preprocess_image(frame)  # must match training
        prediction = model.predict(img)[0][0]

        # Handle swapped class indices
        if reverse_logic:
            prediction = 1 - prediction

        if prediction > CONFIDENCE_THRESHOLD:
            cv2.putText(frame, "Animal Detected", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            threading.Thread(target=play_buzzer).start()
        else:
            cv2.putText(frame, "No Animal", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.imshow("Animal Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            stop_detection()

# Start detection thread
def start_detection():
    threading.Thread(target=detect_animals).start()

# Stop detection
def stop_detection():
    global running, cap
    running = False
    if cap:
        cap.release()
    cv2.destroyAllWindows()

# Exit app
def exit_app():
    stop_detection()
    root.destroy()

# Tkinter UI
root = tk.Tk()
root.title("Railway Animal Detection")
root.geometry("400x200")
root.configure(bg="#1a1a1a")

tk.Label(root, text="Animal Detection System", fg="white", bg="#1a1a1a", font=("Helvetica", 16)).pack(pady=10)
tk.Button(root, text="Start Detection", command=start_detection, bg="#4CAF50", fg="white", width=20, height=2).pack(pady=5)
tk.Button(root, text="Stop Detection", command=stop_detection, bg="#f44336", fg="white", width=20, height=2).pack(pady=5)
tk.Button(root, text="Exit", command=exit_app, bg="#555555", fg="white", width=20, height=2).pack(pady=5)

root.mainloop()
