import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import itertools
import random

# Load dataset
df = pd.read_csv('C:/Users/julie/OneDrive/Documents/MMA/Winter 2 2024/Intro deep learning and AI/churn_data.csv')

# Convert 'TotalCharges' to numeric and handle missing values
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)

# Encode target variable 'Churn'
df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

# Prepare the features and target variable
X = df.drop(['customerID', 'Churn'], axis=1)
y = df['Churn']

# Identify numerical and categorical features
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

# Define transformers
numerical_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

# Column transformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Splitting dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Apply preprocessing
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Adjust SMOTE ratio to try different balancing techniques
smote = SMOTE(random_state=42, sampling_strategy=0.57) 
X_train_smote, y_train_smote = smote.fit_resample(X_train_processed, y_train)

# Convert data to tensors
X_train_tensor = torch.tensor(X_train_smote.astype(np.float32))
y_train_tensor = torch.tensor(y_train_smote.astype(np.float32)).view(-1, 1)
X_test_tensor = torch.tensor(X_test_processed.astype(np.float32))
y_test_tensor = torch.tensor(y_test.values.astype(np.float32)).view(-1, 1)

# DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# Neural Network
class CustomNet(nn.Module):
    def __init__(self, input_size, layer_sizes=[128, 64], activation_fn=F.relu):
        super(CustomNet, self).__init__()
        self.layers = nn.ModuleList()
        for i, layer_size in enumerate(layer_sizes):
            if i == 0:
                self.layers.append(nn.Linear(input_size, layer_size))
            else:
                self.layers.append(nn.Linear(layer_sizes[i-1], layer_size))
        self.output = nn.Linear(layer_sizes[-1], 1)
        self.activation_fn = activation_fn

    def forward(self, x):
        for layer in self.layers:
            x = self.activation_fn(layer(x))
        x = torch.sigmoid(self.output(x))
        return x

# Parameter space for hyperparameter tuning
param_space = {
    'layer_sizes': [(64, 32), (128, 64), (256, 128), (128, 128, 64)],
    'learning_rate': [0.01, 0.001, 0.0001],
    'activation_function': [F.relu, F.tanh]
}

# Function to train the model
def train_model(model, loader, optimizer, criterion, epochs=10):
    model.train()
    for epoch in range(epochs):
        for inputs, labels in loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")

# Random search for hyperparameters
best_accuracy = 0
best_params = None
n_combinations = 10
combinations = list(itertools.product(*param_space.values()))
selected_combinations = random.sample(combinations, n_combinations)

for combination in selected_combinations:
    layer_sizes, learning_rate, activation_fn = combination
    print(f'Testing combination: {combination}')
    
    model = CustomNet(input_size=X_train_smote.shape[1], layer_sizes=layer_sizes, activation_fn=activation_fn)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCELoss()

    train_model(model, train_loader, optimizer, criterion, epochs=10)

    # Evaluate the model
    model.eval()
    with torch.no_grad():
        outputs = model(X_test_tensor)
        predicted = (outputs > 0.5).float()
        y_pred = predicted.numpy()
        y_true = y_test_tensor.numpy()

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    # Update best model if current model has better accuracy
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_params = {
            'layer_sizes': layer_sizes,
            'learning_rate': learning_rate,
            'activation_function': activation_fn,
            'metrics': {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }
        }

print(f'Best Parameters: {best_params} with Metrics - Accuracy: {best_params["metrics"]["accuracy"]}, Precision: {best_params["metrics"]["precision"]}, Recall: {best_params["metrics"]["recall"]}, F1 Score: {best_params["metrics"]["f1_score"]}')
