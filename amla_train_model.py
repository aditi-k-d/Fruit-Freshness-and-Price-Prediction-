import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib
import xgboost as xgb
import os

# ------------------------------
# CONFIGURATION
# ------------------------------

START_DATE = '2022-01-01'
END_DATE = '2024-12-31'

REGIONS = ['Pratapgarh_UP', 'Pune_MH', 'Coimbatore_TN', 'Indore_MP']
QUALITY_CLASSES = ['Fresh', 'Semi-Rotten', 'Rotten']

DATA_PATH = 'amla_price_dataset_prepared.csv'
MODEL_PATH = 'amla_price_model.joblib'
ENCODER_PATH = 'amla_quality_encoder.joblib'

FEATURE_COLS = [
    'Month', 'Is_Peak_Season', 'Rainfall_T_3_Avg_cm',
    'Temp_Avg_C', 'Demand_Index', 'Arrival_Quantity_Kg',
    'Quality_Code',
    'Region_Coimbatore_TN', 'Region_Indore_MP', 'Region_Pune_MH'
]


# ---------------------------------------------------------
#   SYNTHETIC DATA GENERATION (BETTER VERSION)
# ---------------------------------------------------------

def generate_synthetic():
    dates = pd.date_range(START_DATE, END_DATE, freq='D')

    records = []
    rng = np.random.default_rng(42)

    for d in dates:
        for region in REGIONS:

            # 1. Seasonality
            month = d.month
            is_peak = int((month >= 10) or (month <= 2))

            # 2. Simulated “real-world” variables
            rainfall = np.clip(rng.normal(15, 4), 0, 30)
            temp = np.clip(rng.normal(26, 3), 18, 35)
            demand = np.clip(rng.normal(1.0, 0.2), 0.5, 1.5)
            arrival = np.clip(rng.normal(15000, 4000), 6000, 28000)

            # 3. Generate quality
            quality = rng.choice(QUALITY_CLASSES, p=[0.70, 0.25, 0.05])

            # 4. Base price
            seasonal_factor = 45 + 5 * np.sin(2 * np.pi * (month - 3) / 12)

            # 5. Region factor
            region_factor = {
                'Pratapgarh_UP': 1.00,
                'Pune_MH': 1.15,
                'Coimbatore_TN': 0.92,
                'Indore_MP': 1.05
            }[region]

            # 6. Quality factor (stronger difference!)
            quality_factor = {
                'Fresh': 1.00,
                'Semi-Rotten': 0.70,   # decreased more
                'Rotten': 0.45         # decreased strongly
            }[quality]

            # 7. Final price
            price = (
                seasonal_factor *
                region_factor *
                quality_factor +
                (0.15 * demand * 10) -
                (0.10 * rainfall) -
                (arrival / 25000 * 8)
            )

            price = np.clip(price + rng.normal(0, 1.2), 20, 75)

            records.append([
                d, region, quality, month, is_peak,
                rainfall, temp, demand, arrival, round(price, 2)
            ])

    df = pd.DataFrame(records, columns=[
        "Date", "Region", "Amla_Quality", "Month", "Is_Peak_Season",
        "Rainfall_T_3_Avg_cm", "Temp_Avg_C", "Demand_Index",
        "Arrival_Quantity_Kg", "Price_INR_Kg"
    ])

    return df


# ---------------------------------------------------------
#   PREPROCESS DATA
# ---------------------------------------------------------

def preprocess_and_save(df):
    # Encode quality
    le_q = LabelEncoder()
    le_q.fit(QUALITY_CLASSES)

    df["Quality_Code"] = le_q.transform(df["Amla_Quality"])

    # One-hot regions
    df = pd.get_dummies(df, columns=["Region"], prefix="Region", drop_first=True)

    # Ensure all required region columns exist
    for col in ["Region_Coimbatore_TN", "Region_Indore_MP", "Region_Pune_MH"]:
        if col not in df:
            df[col] = 0

    # Final ordering
    df = df[
        FEATURE_COLS + ["Price_INR_Kg"]
    ]

    df.to_csv(DATA_PATH, index=False)
    joblib.dump(le_q, ENCODER_PATH)

    print("✅ Dataset prepared and saved.")
    print("📄 Saved columns:", df.columns.tolist())


# ---------------------------------------------------------
#   TRAIN MODEL
# ---------------------------------------------------------

def train_model():
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURE_COLS]
    y = df["Price_INR_Kg"]

    print("\n🚀 Training XGBoost price model...")

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=350,
        max_depth=6,
        learning_rate=0.07,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42
    )

    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)

    print("✅ Model trained and saved.")
    print("📌 Model path:", MODEL_PATH)


# ---------------------------------------------------------
#   MAIN FUNCTION
# ---------------------------------------------------------

if __name__ == "__main__":
    print("\n=== Generating synthetic dataset ===")
    df = generate_synthetic()

    print("\n=== Preprocessing & saving dataset ===")
    preprocess_and_save(df)

    print("\n=== Training XGBoost model ===")
    train_model()

    print("\n🎉 Training complete! You can now run app.py")
