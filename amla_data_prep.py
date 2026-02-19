import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib 
import os # Ensure os is imported

# --- Configuration (Must match amla_price_predictor_utils.py) ---
START_DATE = '2022-01-01'
END_DATE = '2024-12-31'
REGIONS = ['Pratapgarh_UP', 'Pune_MH', 'Coimbatore_TN', 'Indore_MP']
QUALITY_CLASSES = ['Fresh', 'Semi-Rotten', 'Rotten']
DATA_PATH = 'amla_price_dataset_prepared.csv'
ENCODER_PATH = 'amla_quality_encoder.joblib'

def generate_synthetic_data(start_date, end_date):
    """Generates synthetic time-series data for Amla price prediction."""
    
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    df_raw = pd.DataFrame([(d, r) for d in dates for r in REGIONS], 
                          columns=['Date', 'Region'])
    
    # --- Time Features ---
    df_raw['Month'] = df_raw['Date'].dt.month
    df_raw['Year'] = df_raw['Date'].dt.year
    df_raw['Is_Peak_Season'] = ((df_raw['Month'] >= 10) | (df_raw['Month'] <= 2)).astype(int)
    
    # --- Price / Supply / Demand Drivers ---
    
    # Base Price Fluctuation (Seasonality)
    base_price = 45 + 5 * np.sin(2 * np.pi * (df_raw['Month'] - 3) / 12) 
    
    # Simulate Rainfall, Temperature, Demand, and Arrival
    df_raw['Rainfall_T_3_Avg_cm'] = np.clip(np.random.normal(15, 5, len(df_raw)), 0, 30)
    base_price -= df_raw['Rainfall_T_3_Avg_cm'] * 0.2
    df_raw['Temp_Avg_C'] = np.clip(np.random.normal(25, 4, len(df_raw)), 18, 35)
    df_raw['Demand_Index'] = np.clip(np.random.normal(1.0, 0.2, len(df_raw)), 0.5, 1.5)
    base_price += df_raw['Demand_Index'] * 5
    df_raw['Arrival_Quantity_Kg'] = np.clip(np.random.normal(15000, 5000, len(df_raw)), 5000, 30000)
    base_price -= (df_raw['Arrival_Quantity_Kg'] / 1000) * 0.1
    
    # --- Categorical Features ---
    quality_choices = np.random.choice(QUALITY_CLASSES, size=len(df_raw), 
                                       p=[0.75, 0.20, 0.05])
    df_raw['Amla_Quality'] = quality_choices

    # Region Price Adjustments
    region_factors = {
        'Pratapgarh_UP': 1.0, 
        'Pune_MH': 1.15,      
        'Coimbatore_TN': 0.95, 
        'Indore_MP': 1.05     
    }
    df_raw['Region_Factor'] = df_raw['Region'].map(region_factors)
    
    # --- CRITICAL FIX: STRONGER QUALITY PRICE ADJUSTMENTS ---
    # Rotten quality now penalizes the base price by 50%
    # Semi-Rotten penalizes by 20%
    quality_factors = {
        'Fresh': 1.0, 
        'Semi-Rotten': 0.8, # Was 0.8
        'Rotten': 0.5       # Was 0.5
    }
    df_raw['Quality_Factor'] = df_raw['Amla_Quality'].map(quality_factors)
    
    # --- Final Price Calculation ---
    # Apply the quality factor directly to the base price before final noise
    df_raw['Price_INR_Kg'] = (base_price * df_raw['Region_Factor'] * df_raw['Quality_Factor'] + 
                              np.random.normal(0, 1.5, len(df_raw))) # Reduced final noise
    
    df_raw['Price_INR_Kg'] = np.clip(df_raw['Price_INR_Kg'], 20, 75).round(2) # Adjusted min clip
    
    return df_raw.drop(columns=['Region_Factor', 'Quality_Factor', 'Year'])

def preprocess_and_save(df):
    """Applies required encoding and saves the final dataset."""
    
    # 1. Label Encode Quality
    le_quality = LabelEncoder()
    # Ensure the fit order is consistent, e.g., ['Fresh', 'Semi-Rotten', 'Rotten'] maps to [0, 1, 2]
    # This order determines the 'Quality_Code' values.
    le_quality.fit(QUALITY_CLASSES) 
    df['Quality_Code'] = le_quality.transform(df['Amla_Quality'])
    
    joblib.dump(le_quality, ENCODER_PATH)
    print(f"✅ Quality LabelEncoder saved to {ENCODER_PATH}. Mappings: {dict(zip(le_quality.classes_, le_quality.transform(le_quality.classes_)))}")

    # 2. One-Hot Encode Region
    df_encoded = pd.get_dummies(df, columns=['Region'], prefix='Region', drop_first=True)
    
    # 3. Save the final data set
    df_final = df_encoded.drop(columns=['Date', 'Amla_Quality'], errors='ignore')
    
    FINAL_COLS = ['Month', 'Is_Peak_Season', 'Rainfall_T_3_Avg_cm', 'Temp_Avg_C', 
                  'Demand_Index', 'Arrival_Quantity_Kg', 'Quality_Code',
                  'Region_Coimbatore_TN', 'Region_Indore_MP', 'Region_Pune_MH',
                  'Price_INR_Kg']
    
    for col in FINAL_COLS[:-1]: 
        if col not in df_final.columns:
            df_final[col] = 0
            
    df_final = df_final[FINAL_COLS]
    
    df_final.to_csv(DATA_PATH, index=False)
    print(f"✅ Final prepared dataset saved to {DATA_PATH}")
    print("\n--- CSV Columns for verification ---")
    print(df_final.columns.tolist())


if __name__ == '__main__':
    print("--- Starting Amla Data Preparation ---")
    
    amla_df = generate_synthetic_data(START_DATE, END_DATE)
    preprocess_and_save(amla_df)
    
    print("\n--- Data Preparation Complete. Now run app.py ---")