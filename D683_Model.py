import pandas as pd
import numpy as np

# Load dataset
data = pd.read_csv("raw_data/Telco-Customer-Churn.csv")

# Handle TotalCharges (convert to float, drop missing)
data["TotalCharges"] = data["TotalCharges"].replace(" ", np.nan).astype(float)
data = data.dropna(subset=["TotalCharges"])

# Drop irrelevant columns
data = data.drop(columns=["customerID"])

# Encode binary categorical columns
binary_cols = ["gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling", "Churn"]
for col in binary_cols:
    data[col] = data[col].map({"Yes": 1, "No": 0, "Female": 0, "Male": 1})

# Encode multi-class categorical columns using one-hot encoding
# drop_first=True drops the first category for each column, which serves as the baseline.
# This avoids multicollinearity and lets the model infer the baseline when all one-hot columns are 0.
multi_cat_cols = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod"
]

data = pd.get_dummies(data, columns=multi_cat_cols, drop_first=True)

# No scaling is needed for Random Forest

# Inspect and save preprocessed dataset
#print(data.info())
#print(data.head())

data.to_csv("processed_data/preprocessed_telco_rf.csv", index=False)