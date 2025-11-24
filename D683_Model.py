import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import make_scorer, f1_score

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
    random_state=42,
    class_weight='balanced'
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


#B6: Hyperparameter Tuning:

# Define hyperparameter grid
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}

# Initialize Random Forest with balanced class weights
rf = RandomForestClassifier(random_state=42, class_weight='balanced')

# Use F1 macro as the scoring metric
f1_macro_scorer = make_scorer(f1_score, average='macro')

# Initialize GridSearchCV
grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring=f1_macro_scorer,
    n_jobs=-1
)

# Fit GridSearchCV on training data
grid_search.fit(X_train, y_train)

# Best hyperparameters and cross-validation F1
print("Best hyperparameters found:", grid_search.best_params_)
print("Best cross-validation F1 (macro):", grid_search.best_score_)

# Evaluate tuned model on test data
best_rf = grid_search.best_estimator_
y_pred_best = best_rf.predict(X_test)

print("Tuned Model Test Accuracy:", accuracy_score(y_test, y_pred_best))
print("\nTuned Classification Report:\n", classification_report(y_test, y_pred_best))
print("\nTuned Confusion Matrix:\n", confusion_matrix(y_test, y_pred_best))