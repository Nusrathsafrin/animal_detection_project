import cv2
import os

# Create dataset folders
animal_dir = "dataset/animal"
no_animal_dir = "dataset/no_animal"
os.makedirs(animal_dir, exist_ok=True)
os.makedirs(no_animal_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
img_count = 0

print("Press 'a' to save ANIMAL image")
print("Press 'n' to save NO-ANIMAL image")
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Webcam", frame)

    key = cv2.waitKey(1)

    if key == ord("a"):  # Save as animal
        img_path = os.path.join(animal_dir, f"animal_{img_count}.jpg")
        cv2.imwrite(img_path, frame)
        print(f"Saved: {img_path}")
        img_count += 1

    elif key == ord("n"):  # Save as no animal
        img_path = os.path.join(no_animal_dir, f"no_animal_{img_count}.jpg")
        cv2.imwrite(img_path, frame)
        print(f"Saved: {img_path}")
        img_count += 1

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
