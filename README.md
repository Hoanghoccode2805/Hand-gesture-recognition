# Real-Time Hand Gesture Recognition & Virtual Drawing

**A Computer Vision and Machine Learning project for real-time hand gesture recognition and interactive virtual drawing using a webcam.**

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv" alt="OpenCV">
  <img src="https://img.shields.io/badge/MediaPipe-Hand%20Tracking-orange" alt="MediaPipe">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch" alt="PyTorch">
</p>

---

## 1. Project Overview

This project implements a real-time hand gesture recognition system that allows users to interact with a virtual drawing canvas using hand gestures captured through a webcam.

The system combines Computer Vision, Machine Learning and Deep Learning to recognize four custom-defined hand gestures.

Instead of relying on a pre-trained gesture classification model, a custom dataset is collected and used to train two independent classifiers:

- **Random Forest:** A traditional Machine Learning baseline implemented with Scikit-learn.
- **Multi-Layer Perceptron (MLP):** A custom neural network implemented and trained using PyTorch.

MediaPipe is used exclusively for hand detection and landmark extraction. The gesture classification models are trained independently as part of this project.

The predicted gestures are then translated into interactive commands, enabling users to draw, change pen colors, pause drawing and clear the canvas without touching the keyboard or mouse during normal interaction.


## 2. Project Objectives

The main objectives are:

- Build a webcam-based hand tracking system.
- Extract meaningful hand landmark features.
- Collect and preprocess a custom gesture dataset.
- Develop a Machine Learning classification baseline.
- Implement and train a Deep Learning model using PyTorch.
- Compare both models using appropriate evaluation metrics.
- Integrate the selected classifier into a real-time application.
- Implement an interactive virtual drawing interface.

## 3. System Architecture

The application follows the pipeline below:

```text
              Webcam Input
                    |
                    v
             OpenCV Video Capture
                    |
                    v
           MediaPipe Hand Landmarker
                    |
                    v
          21 Hand Landmark Coordinates
                    |
                    v
            Feature Preprocessing
                    |
                    v
          Gesture Classification Model
                    |
             +------+------+
             |             |
             v             v
        Random Forest      MLP
             |             |
             +------+------+
                    |
                    v
          Gesture Prediction
                    |
                    v
         Prediction Smoothing
                    |
                    v
           Gesture-to-Action
                    |
                    v
           Virtual Drawing App
```

### Technologies

| Technology   | Purpose                                                |
| ------------ | ------------------------------------------------------ |
| Python       | Main programming language                              |
| OpenCV       | Webcam capture, image processing and drawing interface |
| MediaPipe    | Hand detection and landmark extraction                 |
| NumPy        | Numerical operations                                   |
| Pandas       | Dataset management                                     |
| Scikit-learn | Random Forest classification and evaluation            |
| PyTorch      | Neural network implementation and training             |
| Matplotlib   | Data visualization and evaluation plots                |
| Git / GitHub | Version control and project documentation              |

## 4. Hand Gesture Classes

The system recognizes four hand gestures, each associated with a specific application action.

| Gesture   | Description                       | Application Action          |
| --------- | --------------------------------- | --------------------------- |
| Open Palm | Open hand with extended fingers   | Pause drawing / Ready state |
| Fist      | Closed hand                       | Clear the canvas            |
| Peace     | Index and middle fingers extended | Change pen color            |
| Pointing  | Index finger extended             | Draw on the canvas          |

The gesture definitions are kept consistent throughout dataset collection, training and real-time inference.

## 5. Hand Landmark Extraction

MediaPipe Hand Landmarker provides 21 landmarks for each detected hand.

Each landmark contains three coordinates:

- X: Horizontal position.
- Y: Vertical position.
- Z: Relative depth information.

Therefore, each detected hand is represented by:

$$
21 \times 3 = 63 \text{ features}
$$

These landmark coordinates are used as input features for the custom gesture classifiers.

### Feature Preprocessing

To improve robustness, landmark coordinates are preprocessed before model training and inference.

The preprocessing pipeline includes:

1. Extracting the 21 landmarks.
2. Converting landmarks into numerical feature vectors.
3. Applying wrist-relative coordinate normalization.
4. Applying the selected scaling procedure.
5. Preparing the final 63-dimensional feature representation.

The same preprocessing procedure is applied during training and real-time inference to ensure consistency.

## 6. Dataset Collection

A custom dataset was collected using the laptop webcam.

Unlike approaches that directly use a pre-trained gesture classifier, this project uses manually defined gesture labels and trains its own classification models.

### Dataset Characteristics

| Property             | Description                           |
| -------------------- | ------------------------------------- |
| Data source          | Laptop webcam                         |
| Input representation | Hand landmarks                        |
| Number of features   | 63                                    |
| Number of classes    | 4                                     |
| Data format          | CSV                                   |
| Collection method    | Custom webcam-based collection script |
| Dataset size         | 2623 samples                          |

The dataset includes variations in:

- Hand position.
- Hand orientation.
- Distance from the webcam.
- Lighting conditions.
- Recording sessions.

### Dataset Distribution

| Gesture   | Number of Samples |
| --------- | ----------------: |
| Open Palm |               [583] |
| Fist      |               [556] |
| Peace     |               [746] |
| Pointing  |               [738] |
| **Total** |           **[2623]** |

### Train/Test Strategy

To reduce data leakage caused by highly similar consecutive webcam frames, dataset splitting is performed at the recording-session level.

This helps evaluate whether the models can generalize to data collected in different sessions rather than simply memorizing similar samples.

## 7. Machine Learning Models

Two classification approaches were implemented and evaluated.

### 7.1 Random Forest

Random Forest was selected as the traditional Machine Learning baseline.

It combines multiple decision trees and aggregates their predictions to perform multi-class classification.

Initial configuration:

| Hyperparameter       | Value       |
| -------------------- | ----------- |
| Number of estimators | 100         |
| Random state         | 42          |
| Classification task  | Multi-class |
| Input features       | 63          |

The model was implemented using Scikit-learn.

### 7.2 Multi-Layer Perceptron (MLP)

A custom Multi-Layer Perceptron was implemented using PyTorch.

The network receives the 63 hand landmark features and predicts one of four gesture classes.

#### Model Architecture

```text
Input Layer: 63 features
       |
       v
Linear(63, 64)
       |
      ReLU
       |
       v
Linear(64, 32)
       |
      ReLU
       |
       v
Linear(32, 4)
       |
       v
4 Gesture Classes
```

#### Training Configuration

| Component     | Configuration          |
| ------------- | ---------------------- |
| Framework     | PyTorch                |
| Architecture  | Multi-Layer Perceptron |
| Hidden layers | 64, 32                 |
| Activation    | ReLU                   |
| Loss function | CrossEntropyLoss       |
| Optimizer     | Adam                   |
| Learning rate | 0.001                  |
| Batch size    | 32                     |
| Epochs        | [90]                   |

The configuration above represents the initial architecture. Actual training settings and any subsequent modifications are documented in the experiment results.

## 8. Model Evaluation & Experimental Analysis

Both models are evaluated using the same test dataset and evaluation protocol.

The following metrics are used:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Inference latency

### Model Comparison

| Metric            |   Random Forest |             MLP |
| ----------------- | --------------: | --------------: |
| Accuracy          | [0.9524]        | [0.9543] |
| Precision         | [0.9547]        | [0.9568] |
| Recall            | [0.9524]        | [0.9543] |
| F1-score          | [0.9523]        | [0.9541] |
| Inference latency (ms/sample)       | [0.0174] | [0.0022] |


### Confusion Matrix

<p align="center">   
<img src="./results/confusion_matrices.png" alt="Gesture classification confusion matrix" width="650"/> 
</p>

### Experimental Analysis

**Overall Performance**

Both models achieved strong classification performance on the test dataset of 525 samples. The MLP slightly outperformed Random Forest, achieving an accuracy of **95.43%** compared to **95.24%**. It also obtained slightly higher precision and F1-score.

Regarding inference speed, the MLP was faster, with an average latency of **0.0022 ms/sample**, compared to **0.0174 ms/sample** for Random Forest. This suggests that the MLP is a promising choice for real-time gesture classification, although overall application performance also depends on hand tracking and video processing.

**Classification Errors**

The confusion matrices show that both models correctly classified all Open Palm and Fist samples.

The main source of errors was confusion between **Peace and Pointing** gestures. Random Forest misclassified 16 Peace samples as Pointing, while the MLP misclassified 18. Some Pointing samples were also incorrectly classified as Fist or Peace.

These results suggest that Peace and Pointing gestures have similar landmark patterns in certain hand positions, making them more difficult to distinguish.

**Model Limitations**

Although both models achieved good results, their performance may be affected by changes in hand orientation, camera distance and lighting conditions. The models may also struggle with hand positions or variations that are not sufficiently represented in the training dataset.

In addition, the evaluation results are based on the collected test dataset and may not fully reflect performance in every real-world environment.

**Potential Improvements**

Possible improvements include:

- Collecting more diverse samples with different hand orientations, positions and lighting conditions.
- Improving landmark normalization and feature extraction.
- Tuning model hyperparameters to reduce confusion between similar gestures.
- Testing the application under more challenging real-world conditions.
- Improving prediction smoothing to make real-time interactions more stable.

> Overall, both models performed well, with the MLP achieving slightly better classification metrics and lower measured inference latency. Further testing is needed to evaluate their robustness in real-world conditions.

> All numerical results and conclusions should be based on actual experiments conducted with this project.

## 9. Real-Time Inference

After training, the selected classification model is integrated into the webcam application.

The inference pipeline consists of:

1. Capturing a frame from the webcam.
2. Detecting the hand using MediaPipe.
3. Extracting the 21 landmarks.
4. Applying the same preprocessing used during training.
5. Passing the resulting feature vector to the trained classifier.
6. Obtaining the predicted gesture and confidence score.
7. Applying temporal smoothing to reduce unstable predictions.
8. Triggering the corresponding application action.

Prediction smoothing is used to reduce flickering and prevent repeated actions when a gesture is detected across consecutive frames.

## 10. Virtual Drawing Application

The classification output controls an interactive drawing canvas.

### Features

- **Pointing:** Draw using the index fingertip position.
- **Open Palm:** Pause drawing.
- **Peace:** Switch pen colors.
- **Fist:** Clear the canvas.

The index fingertip corresponds to MediaPipe landmark number 8.

Its normalized coordinates are converted into pixel coordinates to determine the drawing position on the canvas.

### Application Preview

<p align="center">
  <img src="./assets/app.png" alt="Hand Gesture Recognition Application" width="750">
</p>

## 11. Project Structure

```text
hand-gesture-recognition/
│
├── data/
│   └── gestures_data.csv
│
├── notebooks/
│   └── exploration.ipynb
│
├── src/
│   ├── air_drawing.py
│   ├── collect_data.py
│   ├── hand_tracking.py
│   ├── preprocessing.py
│   ├── train_rf.py
│   ├── train_mlp.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   ├── random_forest.joblib
│   └── mlp.pth
│
├── results/
│   ├── confusion_matrix.png
│   └── metrics.json
│
├── assets/
│   └── app.png
│
├── tests/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 12. Installation

### Prerequisites

- Python
- A working webcam
- Git

### Step 1: Clone the repository

```bash
git clone https://github.com/Hoanghoccode2805/Hand-gesture-recognition
cd hand-gesture-recognition
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
python app.py
```

Make sure your webcam is accessible and the trained model files are available in the `models/` directory.

## 13. Usage

1. Launch the application.
2. Allow access to the webcam.
3. Position one hand in front of the camera.
4. Wait for the hand tracking system to detect the landmarks.
5. Perform one of the four supported gestures.
6. Interact with the virtual canvas.

The application displays the predicted gesture and, where implemented, its confidence score and processing performance.

## 14. Limitations

The current implementation has several limitations:

- Recognition performance depends on the quality and diversity of the collected dataset.
- Lighting conditions and hand orientation can affect landmark detection.
- The system currently focuses on four predefined gestures.
- Prediction stability depends on temporal smoothing and confidence thresholds.
- Performance may vary across webcam hardware and computing environments.

## 15. Future Improvements

Potential future developments include:

- Expanding the gesture vocabulary.
- Collecting a more diverse dataset.
- Exploring additional feature engineering approaches.
- Experimenting with other classification architectures.
- Improving robustness across different users and environments.
- Adding automated experiment tracking and model versioning.
- Improving application performance and interface design.

## 16. Key Learning Outcomes

Through this project, I gained practical experience in:

- Computer Vision and hand landmark extraction.
- Custom dataset collection and preprocessing.
- Feature engineering for landmark-based classification.
- Traditional Machine Learning with Random Forest.
- Neural network implementation and training with PyTorch.
- Model evaluation and experimental comparison.
- Real-time model inference.
- Integration of Machine Learning models into an interactive application.
- Python project organization and Git version control.

## 17. Author

**Nhat Hoang BUI**

Third-year undergraduate student in Mathematics and Applications – Data Science.

Interested in Data Science, Machine Learning, Deep Learning and Computer Vision.

- GitHub: [Hoanghoccode2805](https://github.com/Hoanghoccode2805)
- LinkedIn: [Bui Nhat Hoang](https://www.linkedin.com/in/bui-nhat-hoang-455634321/)
- Email: hoangbuinhat05@gmail.com

---
**Developed as an academic and personal Machine Learning project.**
