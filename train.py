# train.py (final version, fixed for saving model)
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_PATH = "models/churn_pipeline.pkl"

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

# Convert TotalCharges to numeric and fill missing values
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# 2. Target encode
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 3. Features we will use
features = [
    'gender','SeniorCitizen','Partner','Dependents','tenure',
    'PhoneService','MultipleLines','InternetService','OnlineSecurity',
    'OnlineBackup','DeviceProtection','TechSupport','StreamingTV',
    'Contract','PaperlessBilling','PaymentMethod','MonthlyCharges','TotalCharges'
]

df = df[features + ['Churn']]

X = df[features]
y = df['Churn']

# 4. Define numeric and categorical columns
numeric_cols = ['SeniorCitizen','tenure','MonthlyCharges','TotalCharges']
categorical_cols = [c for c in features if c not in numeric_cols]

# 5. Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ]
)

# 6. Pipeline with SMOTE and classifier
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('clf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
])

# 7. Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 8. Fit model
print("Training pipeline... (this may take a minute)...")
pipeline.fit(X_train, y_train)

# 9. Evaluate
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:,1]

print("\nClassification report:\n")
print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion matrix:\n", cm)

# 10. Feature importance
ohe = pipeline.named_steps['preprocessor'].named_transformers_['cat']
ohe_feature_names = list(ohe.get_feature_names_out(categorical_cols))
feature_names = numeric_cols + ohe_feature_names

importances = pipeline.named_steps['clf'].feature_importances_
fi = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(20)

plt.figure(figsize=(8,6))
sns.barplot(x=fi.values, y=fi.index)
plt.title("Top feature importances")
plt.tight_layout()
os.makedirs("models", exist_ok=True)
plt.savefig("models/feature_importance.png")
plt.close()

# 11. Save pipeline
import os, joblib

MODEL_PATH = "models/churn_pipeline.pkl"
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

joblib.dump(pipeline, MODEL_PATH)
print(f"\n✅ Saved pipeline to {MODEL_PATH}")

