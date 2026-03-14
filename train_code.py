# train_optionA_fast.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# 1) Load dataset
df = pd.read_csv("dataset.csv")   
X = df.drop("Tree_Age_Class", axis=1)
y = df["Tree_Age_Class"] - 1   

# 2) Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3) Scale for SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, "scaler_svm.pkl")

# 4) Train SVM (optional, slower)
print("Training SVM (RBF)...")
svm = SVC(kernel="rbf", C=10, gamma="scale", probability=False)
svm.fit(X_train_scaled, y_train)
svm_pred = svm.predict(X_test_scaled)
svm_acc = accuracy_score(y_test, svm_pred)
svm_f1 = f1_score(y_test, svm_pred, average="weighted")
print(f"SVM acc={svm_acc:.4f}, f1={svm_f1:.4f}")

# 5) Train Random Forest (fast, strong)
print("Training Random Forest...")
rf = RandomForestClassifier(n_estimators=300, max_depth=25, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred, average="weighted")
print(f"RF acc={rf_acc:.4f}, f1={rf_f1:.4f}")

# 6) Train XGBoost (optimized)
print("Training XGBoost (hist, early stopping)...")
xgb = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=8,
    objective="multi:softmax",
    num_class=10,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",   # much faster
    n_jobs=-1,
    use_label_encoder=False,
    eval_metric="mlogloss",
    random_state=42
)

# Use a small validation split for early stopping
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.12, random_state=42, stratify=y_train)

# For XGBoost we don't need scaling for tree models
xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], early_stopping_rounds=30, verbose=50)
xgb_pred = xgb.predict(X_test)
xgb_acc = accuracy_score(y_test, xgb_pred)
xgb_f1 = f1_score(y_test, xgb_pred, average="weighted")
print(f"XGB acc={xgb_acc:.4f}, f1={xgb_f1:.4f}")

# 7) Report & save best model
models = {"SVM": svm_acc, "RandomForest": rf_acc, "XGBoost": xgb_acc}
best_name = max(models, key=models.get)
print("Model accuracies:", models)
print("Best model:", best_name)

if best_name == "SVM":
    joblib.dump(svm, "best_model_svm.pkl")
elif best_name == "RandomForest":
    joblib.dump(rf, "best_model_random.pkl")
else:
    joblib.dump(xgb, "best_model_xgb.pkl")
print("Best model saved to best_model.pkl")
joblib.dump({"svm": svm_acc, "rf": rf_acc, "xgb": xgb_acc}, "metrics_best.pkl")

# 8) Plot accuracy comparison
plt.figure(figsize=(7,4))
sns.barplot(x=list(models.keys()), y=list(models.values()))
plt.ylim(0,1)
plt.title("Model Accuracy Comparison ")
plt.ylabel("Accuracy")
plt.show()

# 9) Confusion matrix for best model
if best_name == "SVM":
    best_pred = svm_pred
elif best_name == "RandomForest":
    best_pred = rf_pred
else:
    best_pred = xgb_pred

cm = confusion_matrix(y_test, best_pred)
plt.figure(figsize=(10,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title(f"Confusion Matrix - {best_name}")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# 10) Feature importance (RF/XGB)
if best_name in ("RandomForest", "XGBoost"):
    importances = rf.feature_importances_ if best_name=="RandomForest" else xgb.feature_importances_
    feat = X.columns
    imp_df = pd.DataFrame({"feature": feat, "importance": importances}).sort_values("importance", ascending=False)
    plt.figure(figsize=(8,6))
    sns.barplot(x="importance", y="feature", data=imp_df)
    plt.title(f"{best_name} Feature Importance")
    plt.show()

# 11) Print classification report
print("Classification report for best model:")
print(classification_report(y_test, best_pred))
