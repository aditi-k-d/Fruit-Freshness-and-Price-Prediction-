import pandas as pd
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import joblib
import os
import numpy as np

# --- Configuration based on training data (must match amla_data_prep.py) ---
REGIONS = ['Pratapgarh_UP', 'Pune_MH', 'Coimbatore_TN', 'Indore_MP']
QUALITY_CLASSES = ['Fresh', 'Semi-Rotten', 'Rotten']

# --- Correct feature order EXACTLY matching the training CSV ---
FEATURE_COLS = [
    'Month', 'Is_Peak_Season', 'Rainfall_T_3_Avg_cm',
    'Temp_Avg_C', 'Demand_Index', 'Arrival_Quantity_Kg',
    'Quality_Code',
    'Region_Coimbatore_TN', 'Region_Indore_MP', 'Region_Pune_MH'
]

# Global model + encoder
xgb_model = None
le_quality = None


# -------------------------------------------------------------------------
#   QUALITY NORMALIZATION (KEY FIX TO PREVENT SAME PRICE ISSUE)
# -------------------------------------------------------------------------
def normalize_quality(yolo_quality):
    """Normalizes YOLO output into exact training labels."""

    q = yolo_quality.strip().lower().replace("_", "-")

    if "fresh" in q:
        return "Fresh"
    elif "semi" in q:        # semi rotten, semi-rotten, etc.
        return "Semi-Rotten"
    elif "rott" in q:
        return "Rotten"
    else:
        return "Semi-Rotten"   # safe fallback


# -------------------------------------------------------------------------
#   PREPARE INPUT FEATURES MATCHING TRAINING CSV
# -------------------------------------------------------------------------
def prepare_new_data(new_data_dict, regions, le_quality):
    df_new = pd.DataFrame([new_data_dict])

    # Date → Month
    df_new['Date'] = pd.to_datetime(df_new['Date'])
    df_new['Month'] = df_new['Date'].dt.month

    # Peak season
    df_new['Is_Peak_Season'] = (
        (df_new['Month'] >= 10) | (df_new['Month'] <= 2)
    ).astype(int)

    # QUALITY ENCODING
    df_new['Quality_Code'] = le_quality.transform(
        [new_data_dict['Amla_Quality']]
    )[0]

    # Correct region one-hot columns (exact order)
    one_hot_order = ['Coimbatore_TN', 'Indore_MP', 'Pune_MH']

    # initialize to 0
    for r in one_hot_order:
        df_new[f'Region_{r}'] = 0

    region_value = new_data_dict['Region']

    # Pratapgarh_UP is the dropped base category → remains all zeros
    if region_value in one_hot_order:
        df_new[f'Region_{region_value}'] = 1

    # Final dataframe in correct order
    return df_new[FEATURE_COLS]


# -------------------------------------------------------------------------
#   MODEL INITIALIZATION
# -------------------------------------------------------------------------
def initialize_price_model():
    global xgb_model, le_quality

    MODEL_PATH = 'amla_price_model.joblib'
    ENCODER_PATH = 'amla_quality_encoder.joblib'
    DATA_PATH = 'amla_price_dataset_prepared.csv'

    # Try to load saved model
    if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
        try:
            xgb_model = joblib.load(MODEL_PATH)
            le_quality = joblib.load(ENCODER_PATH)
            print("✅ Price prediction model loaded successfully.")
            return
        except:
            print("⚠️ Error loading saved model. Retraining...")

    # Dataset must exist
    if not os.path.exists(DATA_PATH):
        print(f"❌ ERROR: Dataset '{DATA_PATH}' missing. Run amla_data_prep.py first!")
        return

    data = pd.read_csv(DATA_PATH)

    # Fit encoder using fixed order
    le_quality = LabelEncoder()
    le_quality.fit(QUALITY_CLASSES)

    X = data[FEATURE_COLS]
    y = data['Price_INR_Kg']

    print("\n--- Training XGBoost Model ---")
    xgb_reg = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=300,
        learning_rate=0.08,
        max_depth=5,
        random_state=42,
        n_jobs=-1
    )
    xgb_reg.fit(X, y)

    joblib.dump(xgb_reg, MODEL_PATH)
    joblib.dump(le_quality, ENCODER_PATH)

    xgb_model = xgb_reg
    print("✅ Model trained and saved.")


# -------------------------------------------------------------------------
#   PREDICT PRICE  (Pune-based, region removed)
# -------------------------------------------------------------------------
def predict_price(yolo_quality):
    """
    Predicts price using Pune-only market assumptions.
    Does NOT require region input anymore.
    """

    if xgb_model is None or le_quality is None:
        print("❌ Price model not initialized.")
        return None, None

    # Normalize quality
    normalized_quality = normalize_quality(yolo_quality)

    # Always use Pune region
    pune_region_code = "Pune_MH"

    # Live assumptions (can later be IoT based)
    current_date = pd.to_datetime('today').normalize()

    live_values = {
        'Date': current_date,
        'Region': pune_region_code,
        'Amla_Quality': normalized_quality,
        'Rainfall_T_3_Avg_cm': 18.0,
        'Temp_Avg_C': 25.0,
        'Demand_Index': 0.85,
        'Arrival_Quantity_Kg': 10000.0,
    }

    X_new = prepare_new_data(live_values, REGIONS, le_quality)

    predicted_price = xgb_model.predict(X_new)[0]

    return predicted_price, live_values
