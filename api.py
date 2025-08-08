import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

print("--- API Server is starting up... ---")

# --- 1. Load the trained model ---
# The model is loaded once when the API starts
model = joblib.load('churn_model_pipeline.joblib')
print("Model loaded successfully.")


# --- 2. Define the input data structure using Pydantic ---
# This ensures that any data sent to our API endpoint has the correct format and data types.
# This structure must match the columns our model was trained on.
class ChurnInput(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float
    # Example:
    # { "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", ... }


# --- 3. Create the FastAPI application ---
app = FastAPI(
    title="Customer Churn Prediction API",
    description="An API to predict whether a customer will churn based on their data.",
    version="1.0"
)


# --- 4. Define the prediction endpoint ---
@app.post("/predict/")
def predict_churn(data: ChurnInput):
    """
    Predicts customer churn. Takes customer data as input and returns
    the churn prediction (1 for Churn, 0 for No Churn).
    """
    # Convert the input data into a pandas DataFrame
    input_df = pd.DataFrame([data.dict()])

    # Make a prediction using the loaded model pipeline
    # The pipeline will handle all preprocessing automatically
    prediction_value = model.predict(input_df)[0]

    # The model outputs a numpy integer (0 or 1), let's convert it to a standard Python int
    prediction = int(prediction_value)

    # Return the prediction in a JSON response
    return {"prediction": prediction}


# --- Health check endpoint ---
@app.get("/")
def read_root():
    return {"status": "API is running"}