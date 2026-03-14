# test_optionA_fast.py
import joblib
import numpy as np
import os

# ---------------------------------------------------------
# 1) AUTO-DETECT BEST MODEL FILE
# ---------------------------------------------------------
print("Detecting best model...")

model_file = None
if os.path.exists("best_model_svm.pkl"):
    model_file = "best_model_svm.pkl"
elif os.path.exists("best_model_random.pkl"):
    model_file = "best_model_random.pkl"
elif os.path.exists("best_model_xgb.pkl"):
    model_file = "best_model_xgb.pkl"
else:
    raise FileNotFoundError("No best_model_*.pkl found. Train the model first!")

print(f"Loading model: {model_file}")
model = joblib.load(model_file)

# ---------------------------------------------------------
# 2) Load scaler ONLY if SVM
# ---------------------------------------------------------
scaler = None
if "svm" in model_file.lower():
    print("Loading SVM scaler...")
    scaler = joblib.load("scaler_svm.pkl")
else:
    print("Scaler not needed for RF/XGBoost.")

# ---------------------------------------------------------
# 3) GET USER INPUTS
# ---------------------------------------------------------
print("\nEnter the following values:")

def get_value(name):
    return float(input(f"{name}: "))

B1 = get_value("B1")
B2 = get_value("B2")
B3 = get_value("B3")
B4 = get_value("B4")
B5 = get_value("B5")
B6 = get_value("B6")
B7 = get_value("B7")
NDVI = get_value("NDVI")
GNDVI = get_value("GNDVI")
NDWI = get_value("NDWI")
NDBI = get_value("NDBI")
DEM = get_value("DEM")
Slope = get_value("Slope")

# ---------------------------------------------------------
# 4) PREPARE INPUT
# ---------------------------------------------------------
data = np.array([[B1, B2, B3, B4, B5, B6, B7,
                  NDVI, GNDVI, NDWI, NDBI,
                  DEM, Slope]])

# Scale only for SVM
if scaler is not None:
    data = scaler.transform(data)

# ---------------------------------------------------------
# 5) PREDICT
# ---------------------------------------------------------
pred = model.predict(data)
pred_age_class = int(pred[0]) + 1   # convert 0–9 to 1–10

# ---------------------------------------------------------
# 6) OUTPUT RESULT
# ---------------------------------------------------------
print("\n🎉 Prediction Completed Successfully!")
print(f"Predicted Tree Age Class = {pred_age_class}")
print(f"Model Used = {model_file}")
