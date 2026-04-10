# 💳 Credit Scoring Model — CodeAlpha Internship

🚀 A Machine Learning project that predicts an individual's creditworthiness based on financial history.

---

## 📌 Project Overview

Financial institutions need to assess whether a person is **eligible for credit** or not.  
This project builds a **Credit Scoring Model** using machine learning algorithms to classify applicants as:

- ✅ **Good Credit Risk**
- ❌ **Bad Credit Risk**

---

## 🎯 Objective

- Analyze financial data such as income, savings, loan amount, etc.
- Predict creditworthiness using classification models
- Evaluate model performance using industry-standard metrics

---

## 🧠 Machine Learning Approach

This is a **supervised classification problem** where:

- Input → Financial features  
- Output → Credit Risk (1 = Good, 0 = Bad)

### 🔹 Algorithms Used:
- Logistic Regression  
- Random Forest (Best Performing)

---

## 📊 Dataset Details

The dataset contains real-world financial attributes:

- Age  
- Sex  
- Job  
- Housing  
- Saving Accounts  
- Checking Account  
- Credit Amount  
- Duration  
- Purpose  
- Credit Risk (Target Variable)  

---

## ⚙️ Tech Stack

- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Matplotlib  
- Seaborn  

---

## 🔄 Project Workflow

1. Data Loading  
2. Data Cleaning (handling missing values)  
3. Feature Engineering (encoding categorical data)  
4. Model Training  
5. Model Evaluation  
6. Visualization  

---

## 📈 Model Evaluation

The model performance is evaluated using:

- Accuracy  
- Precision  
- Recall  
- F1-Score  
- ROC-AUC Score  

---

## 📊 Results

| Model                | Performance |
|---------------------|------------|
| Logistic Regression | Moderate   |
| Random Forest       | High Accuracy & Better Performance |

---

## 📌 Key Insights

- Financial attributes strongly influence credit risk  
- Random Forest performs better due to ensemble learning  
- Proper preprocessing improves model accuracy significantly  

---

## ▶️ How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python model.py