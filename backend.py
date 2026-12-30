
# pyrefly: ignore[missing-import]
import joblib
import pandas as pd

# Load trained machine learning model
model = joblib.load("churn_model.pkl")


def predict_churn(monthly_charges, tenure, contract):

    customer = pd.DataFrame({
        "MonthlyCharges": [monthly_charges],
        "tenure": [tenure],
        "Contract_One year": [
            1 if contract == "One year" else 0
        ],
        "Contract_Two year": [
            1 if contract == "Two year" else 0
        ]
    })

    prediction = model.predict(customer)[0]

    probability = model.predict_proba(customer)[0][1] * 100

    if prediction == 1:
        result = "Customer may leave (YES)"
    else:
        result = "Customer may stay (NO)"

    return result, round(probability, 2)
