# 🩺 Diabetes Prediction Using Machine Learning

## 📌 Project Overview

This project aims to predict whether a person is likely to have diabetes using Machine Learning classification algorithms.

The application takes health-related indicators as input and predicts the diabetes class using the best-performing trained model.

## 🎯 Business Objective

The main objective of this project is to:
- Analyze health-related indicators associated with diabetes.
- Identify patterns in the dataset.
- Build and compare multiple Machine Learning classification models.
- Select the best-performing model.
- Develop an interactive web application using Streamlit.

## 📊 Dataset Information

**Dataset:** Diabetes Health Indicators Dataset (BRFSS 2015)

- Target variable: `Diabetes_binary`
- Total input features: 21
- Problem type: Binary Classification

**Target variable:**
- `0` – No Diabetes
- `1` – Diabetes

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 🤖 Machine Learning Algorithms

Three classification algorithms were implemented and evaluated:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

### Model Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

The best-performing model was selected based on F1-Score and saved using Joblib.

## 🚀 Streamlit Application

An interactive Streamlit application was developed to:
- Collect user health information.
- Perform predictions using the saved model.
- Display the prediction result.

## 📂 Project Structure

```text
Diabetes_Prediction/
│
├── app.py
├── diabetes_model.pkl
├── requirements.txt
├── diabetes_binary_5050split_health_indicators_BRFSS2015.csv
├── Diabetes_Prediction_ML.ipynb
└── README.md
```

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/roshinishaik-DA/Diabetes_Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Diabetes_Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📈 Project Outcome

This project demonstrates an end-to-end Machine Learning workflow, including:

- Data understanding and preprocessing
- Exploratory Data Analysis
- Model building and comparison
- Model evaluation and selection
- Model serialization
- Streamlit application development
- Deployment preparation

## ⚠️ Disclaimer

This application is developed for educational purposes only. Its predictions should not be considered medical advice or a substitute for professional medical diagnosis.

## 👩‍💻 Author

**Shaik Roshini**

GitHub: [roshinishaik-DA](https://github.com/roshinishaik-DA)
