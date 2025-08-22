#!/usr/bin/env python3
"""
Car Price Prediction with Random Forest
Auto-generated basic baseline using your dataset's schema.

Columns detected:
- Numeric: ['year', 'km_driven', 'seats', 'max_power (in bph)', 'Mileage', 'Engine (CC)']
- Categorical: ['name', 'fuel', 'seller_type', 'transmission', 'owner', 'Mileage Unit']
Target: selling_price

Usage:
    python car_price_random_forest.py --data processes2.csv --model-out car_price_random_forest.pkl
"""
import sklearn
print("Using scikit-learn version:", sklearn.__version__)

import argparse
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

def main(args):
    df = pd.read_csv(args.data)

    # Drop obvious index columns if present
    for col in ["Unnamed: 0", "index"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    TARGET = "selling_price"
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}' not found. Available: {list(df.columns)}")

    # Split features/target
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(float)

    # Feature typing
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()

    # Preprocessing
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    # Model
    rf = RandomForestRegressor(
        n_estimators=args.n_estimators,
        random_state=args.random_state,
        n_jobs=-1
    )

    model = Pipeline(steps=[("preprocess", preprocessor), ("rf", rf)])

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )

    # Fit
    model.fit(X_train, y_train)

    # Evaluate
    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = mse ** 0.5


    print(f"Test R^2: {r2:.4f}")
    print(f"Test RMSE: {rmse:,.2f}")

    # Save trained pipeline (preprocessing + model)
    joblib.dump(model, args.model_out)
    print(f"Saved trained pipeline to: {args.model_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="processes2.csv", help="Path to the CSV dataset")
    parser.add_argument("--model-out", type=str, default="car_price_random_forest.pkl", help="Output path for trained model")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test size fraction")
    parser.add_argument("--n-estimators", type=int, default=300, help="Number of trees in the forest")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()
    main(args)
