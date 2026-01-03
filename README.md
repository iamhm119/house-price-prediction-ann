# 🏠 House Price Prediction Using Deep Learning (ANN)

An end-to-end **House Price Prediction System** built using **Artificial Neural Networks (ANN)** and deployed using a **Flask web application**.  
This project covers the complete machine learning workflow from data preprocessing to model deployment.

---

## 📑 Table of Contents
1. Introduction  
2. Data Preprocessing  
3. Neural Network Architecture  
4. Model Training  
5. Model Evaluation  
6. Web Application using Flask  
7. Project Structure  
8. How to Run the Project  

---

## 1️⃣ Introduction
The **House Price Prediction System** is designed to predict house prices based on various features such as location, room details, house age, and other amenities.  

A deep learning regression model built using **Keras (TensorFlow backend)** is trained on housing data.  
Additionally, a **Flask-based web application** provides an intuitive interface where users can input house details and receive predicted prices.

---

## 2️⃣ Data Preprocessing
Before training the model, the dataset undergoes the following preprocessing steps:

- **Data Scaling**  
  Features are scaled using the **Min-Max Scaler** from `scikit-learn` to ensure consistent input ranges for the neural network.

- **Data Splitting**  
  The dataset is split into **training and testing sets** to evaluate model performance accurately.

---

## 3️⃣ Neural Network Architecture
The ANN model is designed for **regression** and consists of multiple dense layers with dropout regularization.

**Architecture Details:**
- **Input Layer**:  
  - 1000 neurons  
  - ReLU activation  

- **Dropout Layer**:  
  - 20% dropout rate  

- **Hidden Layer 1**:  
  - 500 neurons  
  - ReLU activation  

- **Dropout Layer**:  
  - 20% dropout rate  

- **Hidden Layer 2**:  
  - 250 neurons  
  - ReLU activation  

- **Output Layer**:  
  - 1 neuron  
  - Linear activation (for price prediction)

This architecture helps in capturing non-linear relationships while preventing overfitting.

---

## 4️⃣ Model Training
The model is trained using the following configuration:

- **Optimizer**: RMSprop  
- **Loss Function**: Mean Squared Error (MSE)  
- **Batch Size**: 50  
- **Epochs**: 10  
- **Early Stopping**:  
  - Patience: 50 epochs  
  - Prevents overfitting by stopping training when validation loss stops improving

---

## 5️⃣ Model Evaluation
The trained model is evaluated on the test dataset using multiple regression metrics:

- **Mean Absolute Error (MAE)**
- **Mean Squared Error (MSE)**
- **Mean Squared Log Error (MSLE)**
- **R-squared Score (R²)**

These metrics help in understanding both absolute and relative prediction performance.

---

## 6️⃣ Web Application using Flask
A **Flask web application** is developed to deploy the trained ANN model.

### 🔹 Features of the Web App:
- Loads the **pre-trained ANN model** (`model_ann.h5`)
- Uses the saved **scaler** (`scaler.pkl`) for consistent preprocessing
- Accepts user inputs such as:
  - Longitude
  - Latitude
  - House age
  - Number of rooms
  - Other housing features
- Displays the **predicted house price** in real-time

---

## 📸 Application Screenshots

### 🔹 Web Interface
![App UI](images/app_ui.png)

---

## ⚙️ How to Run the Project

1. Install dependencies:
```bash
pip install -r requirements.txt

