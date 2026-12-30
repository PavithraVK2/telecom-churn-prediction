from backend import predict_churn

result, probability = predict_churn(70.70, 2, "Month-to-month")

print("Prediction:", result)
print("Churn probability:", probability, "%")