import os
import shutil
import random

# Paths
dataset_dir = "dataset"  # your current dataset folder
train_dir = os.path.join(dataset_dir, "train")
val_dir = os.path.join(dataset_dir, "val")

# Create train and val directories
for folder in [train_dir, val_dir]:
    os.makedirs(folder, exist_ok=True)
    os.makedirs(os.path.join(folder, "animal"), exist_ok=True)
    os.makedirs(os.path.join(folder, "no_animal"), exist_ok=True)

# Function to split images
def split_data(class_name, split_ratio=0.8):
    class_path = os.path.join(dataset_dir, class_name)
    images = os.listdir(class_path)
    random.shuffle(images)

    split_index = int(len(images) * split_ratio)
    train_images = images[:split_index]
    val_images = images[split_index:]

    # Copy to train
    for img in train_images:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(train_dir, class_name, img))

    # Copy to val
    for img in val_images:
        shutil.copy(os.path.join(class_path, img),
                    os.path.join(val_dir, class_name, img))

# Split both classes
split_data("animal")
split_data("no_animal")

print("Dataset successfully split into train and val folders!")
