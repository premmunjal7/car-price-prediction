import streamlit as st
import pandas as pd
import joblib

# Load model
@st.cache_resource
def load_model():
    return joblib.load("car_price_random_forest.pkl")

model = load_model()

st.title("🚗 Car Price Prediction App")
st.write("Enter the car details below to estimate its selling price:")

# ---- Input fields ----
name = st.selectbox("Car Brand", 
    ["Maruti", "Hyundai", "Toyota", "Ford", "Honda", "Mahindra", "Tata", "BMW", "Mercedes-Benz"]
)

year = st.slider("Year of Manufacture", 1995, 2024, 2018)
km_driven = st.number_input("Kilometers Driven", min_value=0, max_value=300000, value=50000, step=1000)

fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
seller_type = st.selectbox("Seller Type", ["Individual", "Dealer", "Trustmark Dealer"])
transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
owner = st.selectbox("Owner", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])

seats = st.slider("Seats", 2, 10, 5)
max_power = st.number_input("Max Power (in bhp)", min_value=20.0, max_value=600.0, value=80.0, step=1.0)
mileage = st.number_input("Mileage", min_value=5.0, max_value=35.0, value=18.0, step=0.1)
mileage_unit = st.selectbox("Mileage Unit", ["kmpl", "km/kg"])
engine = st.number_input("Engine Capacity (CC)", min_value=600, max_value=5000, value=1197, step=50)

# ---- Create input dataframe ----
input_df = pd.DataFrame([{
    "name": name,
    "year": year,
    "km_driven": km_driven,
    "fuel": fuel,
    "seller_type": seller_type,
    "transmission": transmission,
    "owner": owner,
    "seats": seats,
    "max_power (in bph)": max_power,
    "Mileage Unit": mileage_unit,
    "Mileage": mileage,
    "Engine (CC)": engine
}])

# ---- Prediction ----
if st.button("Predict Price"):
    prediction = model.predict(input_df)[0]
    st.success(f"💰 Estimated Selling Price: ₹{prediction:,.0f}")
