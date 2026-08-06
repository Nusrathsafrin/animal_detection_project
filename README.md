# 🐾 Deep Learning for Wildlife Detection and Train Accident Prevention

## 📌 Overview

This project is a deep learning–based wildlife detection system designed to help prevent train accidents caused by animals entering railway tracks. A Convolutional Neural Network (CNN) is trained to classify whether an animal is present in the camera frame. When an animal is detected, the system immediately triggers an alarm to alert railway personnel.

The project combines deep learning, computer vision, and real-time image processing to demonstrate how AI can contribute to railway safety and wildlife conservation.

---

## ✨ Features

* Real-time animal detection using a webcam
* CNN-based binary image classification
* Image preprocessing and dataset splitting
* Model training using TensorFlow and Keras
* Alarm (buzzer) triggered when an animal is detected
* Modular Python code for easier maintenance
* Simple and easy-to-use interface

---

## 🛠️ Technologies Used

* Python
* TensorFlow
* Keras
* OpenCV
* NumPy
* Pillow

---

## 📂 Project Structure

```text
animal_detection_project/
│
├── assets/
│   └── buzzer.mp3
│
├── dataset/
│   ├── animal/
│   ├── no_animal/
│   ├── train/
│   │   ├── animal/
│   │   └── no_animal/
│   └── val/
│       ├── animal/
│       └── no_animal/
│
├── app.py
├── detect.py
├── main.py
├── model.py
├── model_train.py
├── split_dataset.py
├── utils.py
├── animal_detector_model.h5
├── requirements.txt
└── README.md
```

---

## 🧠 Model

The model is built using a Convolutional Neural Network (CNN) with TensorFlow and Keras. It is trained to classify images into two categories:

* Animal
* No Animal

After training, the model is saved as:

```text
animal_detector_model.h5
```
## Pre-trained Model

The trained model (`animal_detector_model.h5`) is not included in this repository because of GitHub's file upload limitations.

To generate the model, run:

```bash
python model_train.py
```

Alternatively, you can use your own trained model by placing it in the project root with the name:

animal_detector_model.h5
---

## 📊 Dataset

The dataset consists of two classes:

* **animal** – Images containing animals
* **no_animal** – Images without animals

The dataset is split into training and validation folders before model training.

## 📝 Note

This repository does not include the dataset. Users can prepare their own dataset following the required folder structure and retrain the model using `model_train.py`.
---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/Nusrathsafrin/animal_detection_project.git
```

Move into the project folder:

```bash
cd animal_detection_project
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

Start the application:

```bash
python app.py
```

or

```bash
python main.py
```

The webcam will open and begin monitoring for animals.

If an animal is detected:

* Detection message is displayed.
* Alarm sound is played using the buzzer.

---



## 🔮 Future Improvements

* Support multiple animal species
* Improve detection accuracy with larger datasets
* Integrate SMS or email alerts
* Deploy on Raspberry Pi or edge devices
* Connect with IoT sensors for smart railway monitoring

---

## 👩‍💻 Author

**Nusrath Safrin M**

MCA Student | Python Developer | AI & Machine Learning Enthusiast

GitHub: https://github.com/Nusrathsafrin

---

## 📄 License

This project is licensed under the MIT License.
