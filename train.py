import pandas as pd
import numpy as np
import joblib # Used for saving our model

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

print("--- Training Script Started ---")

# --- 1. Load and Prepare the Data ---
df = pd.read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')

# Fix the 'TotalCharges' column
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(0, inplace=True)

# Convert the 'Churn' column to 1s and 0s
df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

# Separate features (X) and target (y)
X = df.drop(['customerID', 'Churn'], axis=1)
y = df['Churn']

# --- 2. Define the Preprocessing Pipeline ---
# Identify numerical and categorical columns automatically
numerical_cols = X.select_dtypes(include=np.number).columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns

# Create the preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

# --- 3. Define and Train the Model Pipeline ---
# We now train on the ENTIRE dataset.
# The train/test split was for evaluation in the notebook.
# Now, we want our final model to learn from all available data.
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42))
])

print("Training the final model on all data...")
model_pipeline.fit(X, y)
print("Training complete!")

# --- 4. Save the Model ---
# This is the most important step! We save the entire trained pipeline to a single file.
joblib.dump(model_pipeline, 'churn_model_pipeline.joblib')
print("Model pipeline saved successfully as 'churn_model_pipeline.joblib'")

print("--- Training Script Finished ---")