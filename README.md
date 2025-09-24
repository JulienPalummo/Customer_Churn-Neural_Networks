# 📉 Customer Churn Prediction with Neural Networks

This repository applies **feed-forward neural networks** in PyTorch to predict **customer churn** for a telecommunications company.  
The goal is to design, tune, and evaluate deep learning architectures that can effectively identify customers at risk of leaving, using demographic, account, and service-related features .  

---

## 📂 Project Structure

- `Assignment_2-Julien_Palummo-2.py` → Python script implementing preprocessing, neural network training, and evaluation.  
- `Assignment_2-Julien_Palummo.pdf` → Final report with methodology, results, and analysis .  

---

## 📊 Dataset

The dataset comes from a **telecommunications provider** and includes:  
- **Demographics** → age, gender, marital status.  
- **Account information** → tenure, service plans, billing, and payment methods.  
- **Service details** → internet service type, security add-ons, digital TV subscriptions.  
- **Target variable** → churn (binary: 1 = left, 0 = stayed).  

This rich mix of features enables both behavioral and financial insights into **customer retention** .  

---

## ⚙️ Workflow

### 1. Preprocessing
- Converted *TotalCharges* to numeric; imputed missing values with mean.  
- Encoded categorical features with **one-hot encoding**.  
- Standardized numerical features using **StandardScaler**.  
- Balanced dataset with **SMOTE** to handle class imbalance.  
- Split into **80% training / 20% testing**.  

### 2. Model Design
- Implemented fully connected neural nets with PyTorch.  
- Architectures tested:  
  - Simple → 1 hidden layer, 64 units.  
  - Complex → 3 hidden layers, up to 256 units.  
  - Best → **2 layers (128, 64 units)**.  
- Activation functions: **ReLU** (best) and **Tanh**.  
- Optimizer: **Adam** with binary cross-entropy loss.  
- Learning rates tested: 0.01, 0.001, 0.0001.  

### 3. Training & Tuning
- Random search over architecture, activation, and learning rate.  
- Models trained for **10 epochs** each.  
- Evaluation with **accuracy, precision, recall, and F1**.  

---

## 📈 Results

- Best model: **2 hidden layers (128, 64 units), ReLU, LR=0.01**.  
- Achieved:  
  - **Accuracy:** ~80.4%  
  - **Precision:** 63%  
  - **Recall:** 63%  
  - **F1 score:** 63%   

✅ Model effectively balances complexity and predictive power.  
⚠️ Future improvements: dropout regularization, advanced architectures, richer feature engineering.  

---

## 🛠️ Tech Stack

- **Language:** Python  
- **Frameworks:** PyTorch, scikit-learn, imbalanced-learn  
- **Techniques:** Feed-forward neural networks, SMOTE, hyperparameter tuning, binary classification  

