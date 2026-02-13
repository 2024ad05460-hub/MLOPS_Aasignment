# =========================================================
# 0. Imports
# =========================================================
import gdown
import pandas as pd
import os
import time
import numpy as np
import matplotlib.pyplot as plt
import pickle

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error
)

# =========================================================
# 1. Load Dataset from Google Drive
# =========================================================
file_id = "1X-3-Y1GkthH_AHnlrn7C0MftsoWbgNWY"
output = "predictive_maintenance.csv"

if not os.path.exists(output):
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, output, quiet=False)

df = pd.read_csv(output)
print("Data loaded successfully!", df.shape)

# =========================================================
# 2. Targets: Failure + RUL
# =========================================================
y_failure = df["Machine failure"]
RUL_MAX = df["Tool wear [min]"].max()
y_rul = RUL_MAX - df["Tool wear [min]"]

X = df.drop(columns=["Machine failure", "Tool wear [min]"])

# =========================================================
# 3. Encoding & Scaling
# =========================================================
X = pd.get_dummies(X, drop_first=True)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================================================
# 4. Train-Test Split
# =========================================================
X_train, X_test, \
y_fail_train, y_fail_test, \
y_rul_train, y_rul_test = train_test_split(
    X_scaled,
    y_failure,
    y_rul,
    test_size=0.2,
    stratify=y_failure,
    random_state=42
)

# =========================================================
# 5. Single-Core Random Forest (Baseline)
# =========================================================
start = time.time()
rf_single = RandomForestClassifier(
    n_estimators=200,
    n_jobs=1,
    random_state=42
)
rf_single.fit(X_train, y_fail_train)
T1 = time.time() - start

print(f"\nSingle-core training time: {T1:.2f}s")

# =========================================================
# 6. Multi-Core Random Forest (Scalability Study)
# =========================================================
core_list = [1, 2, 4, 8]
scalability_results = []

for c in core_list:
    print(f"\n--- Running with {c} core(s) ---")

    start = time.time()
    rf = RandomForestClassifier(
        n_estimators=200,
        n_jobs=c,
        random_state=42
    )
    rf.fit(X_train, y_fail_train)
    train_time = time.time() - start

    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_fail_test, y_pred)
    f1 = f1_score(y_fail_test, y_pred)

    start = time.time()
    _ = rf.predict(X_test)
    response_time = time.time() - start

    tree_size = len(pickle.dumps(rf.estimators_[0]))
    comm_cost_mb = (tree_size * len(rf.estimators_)) / (1024 * 1024)

    speedup = T1 / train_time
    efficiency = speedup / c

    scalability_results.append({
        "Cores": c,
        "Training Time (s)": train_time,
        "Speedup": speedup,
        "Efficiency": efficiency,
        "Accuracy": acc,
        "F1-score": f1,
        "Response Time (s)": response_time,
        "Comm Cost (MB)": comm_cost_mb
    })

scal_df = pd.DataFrame(scalability_results)
rf_fail_parallel = rf  # 8-core model

# =========================================================
# 7. Failure Prediction Evaluation (8 cores)
# =========================================================
y_fail_pred = rf_fail_parallel.predict(X_test)
accuracy = accuracy_score(y_fail_test, y_fail_pred)
f1 = f1_score(y_fail_test, y_fail_pred)
cm = confusion_matrix(y_fail_test, y_fail_pred)

print("\nFailure Prediction Performance (8 cores):")
print(f"Accuracy : {accuracy:.4f}")
print(f"F1-score : {f1:.4f}")
print("Confusion Matrix:\n", cm)

# =========================================================
# 7A. Response Time – Failure Inference
# =========================================================
start = time.time()
_ = rf_fail_parallel.predict(X_test)
failure_response_time = time.time() - start

# =========================================================
# 8. RUL Regression (Parallel – 8 cores)
# =========================================================
start = time.time()
rf_rul = RandomForestRegressor(
    n_estimators=200,
    n_jobs=8,
    random_state=42
)
rf_rul.fit(X_train, y_rul_train)
rul_train_time = time.time() - start

# =========================================================
# 9. RUL Evaluation
# =========================================================
y_rul_pred = rf_rul.predict(X_test)
mse = mean_squared_error(y_rul_test, y_rul_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_rul_test, y_rul_pred)

print("\nRUL Prediction Performance:")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"MAE  : {mae:.2f}")

# =========================================================
# 9A. Response Time – RUL Inference
# =========================================================
start = time.time()
_ = rf_rul.predict(X_test)
rul_response_time = time.time() - start

# =========================================================
# 10. Communication Cost Estimation (8 cores)
# =========================================================
tree_size = len(pickle.dumps(rf_fail_parallel.estimators_[0]))
num_trees = len(rf_fail_parallel.estimators_)
comm_cost_mb = (tree_size * num_trees) / (1024 * 1024)

# =========================================================
# 11. System Performance Summary
# =========================================================
row_8 = scal_df[scal_df["Cores"] == 8].iloc[0]

print("\n===== SYSTEM PERFORMANCE SUMMARY (8 CORES) =====")
print(f"Training Time               : {row_8['Training Time (s)']:.2f}s")
print(f"Speedup                     : {row_8['Speedup']:.2f}x")
print(f"Parallel Efficiency         : {row_8['Efficiency']:.2f}")
print(f"Failure Accuracy            : {accuracy:.4f}")
print(f"Failure F1-score            : {f1:.4f}")
print(f"RUL RMSE                    : {rmse:.2f}")
print(f"Failure Response Time       : {failure_response_time:.4f}s")
print(f"RUL Response Time           : {rul_response_time:.4f}s")
print(f"Communication Cost          : {comm_cost_mb:.2f} MB")
print("===============================================")

# =========================================================
# 12. Scalability Plots
# =========================================================
plt.figure()
plt.plot(scal_df["Cores"], scal_df["Speedup"], marker='o')
plt.xlabel("Number of Cores")
plt.ylabel("Speedup")
plt.title("Strong Scalability: Speedup vs Cores")
plt.grid(True)
plt.savefig("speedup_scalability.png")
plt.show()

plt.figure()
plt.plot(scal_df["Cores"], scal_df["Efficiency"], marker='o')
plt.xlabel("Number of Cores")
plt.ylabel("Parallel Efficiency")
plt.title("Scalability: Parallel Efficiency vs Cores")
plt.grid(True)
plt.savefig("efficiency_scalability.png")
plt.show()

# =========================================================
# 13. Final Report Tables (Required Output)
# =========================================================
final_table = pd.DataFrame({
    "Metric": [
        "Training Time (1 core)",
        "Training Time (8 cores)",
        "Speedup (8 cores)",
        "Parallel Efficiency",
        "Failure Accuracy",
        "Failure F1-score",
        "RUL RMSE",
        "Failure Response Time",
        "RUL Response Time",
        "Communication Cost (MB)"
    ],
    "Value": [
        f"{T1:.2f}s",
        f"{row_8['Training Time (s)']:.2f}s",
        f"{row_8['Speedup']:.2f}x",
        f"{row_8['Efficiency']:.2f}",
        f"{accuracy:.4f}",
        f"{f1:.4f}",
        f"{rmse:.2f}",
        f"{failure_response_time:.4f}s",
        f"{rul_response_time:.4f}s",
        f"{comm_cost_mb:.2f}"
    ]
})

print("\n================ FINAL CONSOLIDATED RESULTS ================")
print(final_table.to_string(index=False))
print("============================================================")

print("\n===== FULL SCALABILITY METRICS (ALL CORES) =====")
print(scal_df.to_string(index=False))
print("================================================")
