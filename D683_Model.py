import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
data = pd.read_csv("raw_data/Telco-Customer-Churn.csv")


# B1: Prepocess Data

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

# B2: Build AI/ML Algorithm

# Load preprocessed dataset
data = pd.read_csv("processed_data/preprocessed_telco_rf.csv")

# Separate features and target
X = data.drop(columns=["Churn"])
y = data["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

rf_model = RandomForestClassifier(
    n_estimators=100,        # number of trees
    max_depth=None,          # unlimited depth
    random_state=42
)

# B3: Train Model:
rf_model.fit(X_train, y_train)

#B4: Evaluate Model:

# Predictions on test set
y_pred = rf_model.predict(X_test)

# Metrics
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# B5: Cross-validation

# Apply 5-fold cross-validation on the training data
cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='accuracy')

print("\nCross-validation scores (accuracy) for each fold:", cv_scores)
print("Average cross-validation accuracy:", cv_scores.mean())



