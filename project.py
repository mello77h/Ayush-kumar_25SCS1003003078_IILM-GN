import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import warnings

warnings.filterwarnings('ignore')

print("--- PROJECT: Climate Change Impact (Using 4 CSV Files) ---")


print("\n[Step 1] Loading data from CSV files...")


files = ['jatamanshi_north_himalayas.csv', 'guggul_west_desert.csv', 'sarpagandha_south_ghats.csv', 'ashwagandha_central_plains.csv']
data_list = []

for filename in files:
    try:
        df_temp = pd.read_csv(filename)
        data_list.append(df_temp)
        print(f" -> Loaded {filename} successfully.")
    except FileNotFoundError:
        print(f"ERROR: Could not find {filename}. Make sure you saved it in this folder!")

# Combine them into one dataset
final_df = pd.concat(data_list, ignore_index=True)
print(f"Total Data Rows: {len(final_df)}")


features = ['Avg_Temp_C', 'Rainfall_mm', 'Soil_Moisture', 'Altitude_m']
target = 'Risk_Level'

X = final_df[features]
y = final_df[target]


print("\n[Step 3] Training Model...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


print("\n[Step 4] Results...")
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print(classification_report(y_test, y_pred))

+
print("\n--- LIVE INTERACTIVE MODE ---")
print("Enter values to test the model:")

try:
   
    user_temp = float(input("1. Enter Temperature (°C): "))
    user_rain = float(input("2. Enter Rainfall (mm): "))
    user_moist = float(input("3. Enter Soil Moisture (%): "))
    user_alt = float(input("4. Enter Altitude (m): "))

   
    user_case = [[user_temp, user_rain, user_moist, user_alt]]
    user_pred = model.predict(user_case)[0]

   
    labels = {0: "Healthy (Low Risk)", 1: "Stressed (Medium Risk)", 2: "ENDANGERED (High Risk)"}
    
    print(f"\n>>> AI PREDICTION: The plant status is {labels[user_pred]}")

except ValueError:
    print("Please enter valid numbers only!")