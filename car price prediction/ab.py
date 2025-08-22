import pandas as pd
import joblib

# Load trained pipeline
model = joblib.load("car_price_random_forest.pkl")

# Example 1: take a real row from your dataset (without target)
df = pd.read_csv("processes2.csv")
df = df.drop(columns=["Unnamed: 0", "selling_price"])  # drop target + index
sample1 = df.iloc[[0]]  # first car in dataset
print("Sample from dataset:", sample1.to_dict(orient="records")[0])
print("Predicted price:", model.predict(sample1)[0])

# Example 2: create a new custom car entry
sample2 = pd.DataFrame([{
    "name": "Hyundai",
    "year": 2018,
    "km_driven": 45000,
    "fuel": "Petrol",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner",
    "seats": 5,
    "max_power (in bph)": 83.0,
    "Mileage Unit": "kmpl",
    "Mileage": 19.0,
    "Engine (CC)": 1197
}])

print("\nCustom sample:", sample2.to_dict(orient="records")[0])
print("Predicted price:", model.predict(sample2)[0])
