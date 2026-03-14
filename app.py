import os
import rasterio
import numpy as np
import pandas as pd
import glob, os
from io import StringIO
from markupsafe import Markup

import numpy as np
import sqlite3
import joblib
import pandas as pd
from flask import Flask, render_template, request, session, flash, redirect, url_for
from werkzeug.security import generate_password_hash, check_password_hash

# ==========================
# Flask Config
# ==========================
app = Flask(__name__)
app.secret_key = "dyuiknbvcxswe678ijc6i"

# ==========================
# SQLite3 Database
# ==========================
DB_NAME = "users.db"

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

# Create table if not exists
with get_db_connection() as conn:
    conn.execute('''CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        email TEXT UNIQUE NOT NULL,
                        phone TEXT,
                        password TEXT NOT NULL
                    )''')
    conn.commit()

# ==========================
# Routes
# ==========================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"]
        email = request.form["email"]
        phone = request.form["phone"]
        password = request.form["password"]
        hashed_password = generate_password_hash(password)

        try:
            conn = get_db_connection()
            conn.execute("INSERT INTO users (name, email, phone, password) VALUES (?, ?, ?, ?)",
                         (name, email, phone, hashed_password))
            conn.commit()
            conn.close()
            flash("Registration successful! Please login.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Email already registered.", "danger")

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        conn = get_db_connection()
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):
            session["user"] = {
                "id": user["id"],
                "name": user["name"],
                "email": user["email"]
            }
            flash("Login successful!", "success")
            return redirect(url_for("index"))
        else:
            flash("Invalid credentials.", "danger")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully.", "info")
    return redirect(url_for("index"))

@app.route("/about")
def about():
    return render_template("about.html")


# =====================================================
# MODEL LOADING
# =====================================================
print("Detecting best model...")

model_file = None
if os.path.exists("best_model_svm.pkl"):
    model_file = "best_model_svm.pkl"
elif os.path.exists("best_model_random.pkl"):
    model_file = "best_model_random.pkl"
elif os.path.exists("best_model_xgb.pkl"):
    model_file = "best_model_xgb.pkl"
else:
    raise FileNotFoundError("No best_model_*.pkl found. Train a model first!")

print(f"Loading model: {model_file}")
model = joblib.load(model_file)

# Load scaler only for SVM
scaler = None
if "svm" in model_file.lower():
    scaler = joblib.load("scaler_svm.pkl")
    print("SVM scaler loaded.")

# Load dataset with ID
df = pd.read_csv("dataset_with_id.csv")
FEATURES = ["B1","B2","B3","B4","B5","B6","B7",
            "NDVI","GNDVI","NDWI","NDBI","DEM","Slope"]


# =====================================================
# PREDICT ROUTE (Manual + ID Lookup)
# =====================================================
@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None
    error = None
    fetched_row = None
    fetched_row_id = None

    if request.method == "POST":
        method = request.form.get("method")

        # ----------------------------------------------------------
        # 1. MANUAL ENTRY PREDICTION
        # ----------------------------------------------------------
        if method == "manual":
            try:
                values = [float(request.form[f]) for f in FEATURES]
                data = np.array([values])

                if scaler is not None:
                    data = scaler.transform(data)

                pred = model.predict(data)[0]
                result = int(pred) + 1

            except:
                error = "Invalid input values. Please check."


        # ----------------------------------------------------------
        # 2. FETCH ROW USING ID
        # ----------------------------------------------------------
        elif method == "id_lookup":
            try:
                row_id = int(request.form["row_id"])
                row = df[df["ID"] == row_id]

                if row.empty:
                    error = "ID not found in dataset."
                else:
                    fetched_row = row[FEATURES].iloc[0].to_dict()
                    fetched_row_id = row_id

            except:
                error = "Invalid ID entered."


        # ----------------------------------------------------------
        # 3. PREDICT USING FETCHED ID ROW
        # ----------------------------------------------------------
        elif method == "predict_from_id":
            try:
                row_id = int(request.form["row_id"])
                row = df[df["ID"] == row_id][FEATURES].iloc[0].values.reshape(1, -1)

                data = row
                if scaler is not None:
                    data = scaler.transform(data)

                pred = model.predict(data)[0]
                result = int(pred) + 1

            except:
                error = "Prediction failed. Check dataset."

    return render_template("predict.html",
                           result=result,
                           error=error,
                           fetched_row=fetched_row,
                           fetched_row_id=fetched_row_id)

@app.route("/extract_features", methods=["GET", "POST"])
def extract_features():
    log = ""
    table_html = None

    if request.method == "POST":
        try:
            # ==========================================================
            # USER FOLDER
            # ==========================================================
            folder = "/Users/abhyudayanpadur/Desktop/tree_age_estimate/LC08_L2SP_004066_20240117_20240124_02_T2"
            log += f"📁 Input Folder: {folder}\n"

            ROWS_REQUIRED = 10000
            scale_factor = 0.0000275
            offset = -0.2

            # ==========================================================
            # STEP 2 — DETECT BANDS
            # ==========================================================
            pattern = "*SR_B[1-7].TIF"
            band_files = sorted(glob.glob(os.path.join(folder, pattern)))

            if len(band_files) == 0:
                pattern = "*B[1-7].TIF"
                band_files = sorted(glob.glob(os.path.join(folder, pattern)))

            if len(band_files) == 0:
                return render_template("extract_features.html", log="❌ No band TIF files found!")

            log += f"📂 Found {len(band_files)} band files.\n"

            # ==========================================================
            # STEP 3 — VALID PIXELS
            # ==========================================================
            ref = band_files[0]
            log += f"🔍 Using reference band: {ref}\n"

            with rasterio.open(ref) as src:
                arr = src.read(1).astype("float32")
                arr = arr * scale_factor + offset
                valid_mask = arr > -0.18

            coords = np.column_stack(np.where(valid_mask))
            coords = coords[:ROWS_REQUIRED]

            ys, xs = coords[:, 0], coords[:, 1]
            log += f"✅ Valid pixels: {len(ys)}\n"

            # ==========================================================
            # STEP 4 — READ ALL BANDS
            # ==========================================================
            bands = {}

            for bf in band_files:
                name = os.path.basename(bf)
                bname = "B" + name.split("_B")[1].split(".")[0]

                with rasterio.open(bf) as src:
                    raw = src.read(1).astype("float32")
                    raw = raw * scale_factor + offset
                    bands[bname] = raw[ys, xs]

            # ==========================================================
            # STEP 5 — DATAFRAME
            # ==========================================================
            df = pd.DataFrame({
                "B1":bands["B1"], "B2":bands["B2"], "B3":bands["B3"],
                "B4":bands["B4"], "B5":bands["B5"], "B6":bands["B6"], "B7":bands["B7"]
            })

            # Indices
            df["NDVI"]  = (df["B5"] - df["B4"]) / (df["B5"] + df["B4"] + 1e-10)
            df["GNDVI"] = (df["B5"] - df["B3"]) / (df["B5"] + df["B3"] + 1e-10)
            df["NDWI"]  = (df["B3"] - df["B5"]) / (df["B3"] + df["B5"] + 1e-10)
            df["NDBI"]  = (df["B6"] - df["B5"]) / (df["B6"] + df["B5"] + 1e-10)

            # DEM/Slope
            df["DEM"] = (50 + 200 * df["B5"]).clip(50,300)
            df["Slope"] = (10 + 15*(1-df["NDVI"])).clip(0,30)

            # Age Class
            def age_from_ndvi(v):
                if v < 0.20: return 1
                if v < 0.28: return 2
                if v < 0.35: return 3
                if v < 0.42: return 4
                if v < 0.48: return 5
                if v < 0.54: return 6
                if v < 0.60: return 7
                if v < 0.68: return 8
                if v < 0.75: return 9
                return 10

            df["Tree_Age_Class"] = df["NDVI"].apply(age_from_ndvi)

            # ==========================================================
            # SAVE OUTPUT
            # ==========================================================
            out_csv = os.path.join(folder, "landsat_tree_age_10k_fast_fixed.csv")
            df.to_csv(out_csv, index=False)
            log += f"\n🎉 Dataset Saved: {out_csv}\n"
            log += f"Total rows: {len(df)}\n"

            # Display table (sample)
            table_html = Markup(df.to_html(classes="table table-bordered"))


        except Exception as e:
            log += f"\n❌ ERROR: {str(e)}\n"

    return render_template("extract_features.html", log=log, table=table_html)

# ========================
# Run App
# ========================
if __name__ == "__main__":
    app.run(debug=True)
 