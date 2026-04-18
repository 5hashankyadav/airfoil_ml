import matplotlib
matplotlib.use('TkAgg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error


df = pd.read_csv("data/airfoil_dataset.csv")

X = df[[
    "Alpha",
    "reynolds",
    "max_camber_pct",
    "camber_pos_pct",
    "max_thickness_pct"
]]

y = df[["Cl", "Cd"]]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = MultiOutputRegressor(
    RandomForestRegressor(n_estimators=200, random_state=42)
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

rmse_cl = np.sqrt(mean_squared_error(y_test["Cl"], y_pred[:, 0]))
rmse_cd = np.sqrt(mean_squared_error(y_test["Cd"], y_pred[:, 1]))

print("Cl RMSE:", rmse_cl)
print("Cd RMSE:", rmse_cd)

plt.figure()

# Cl plot
plt.subplot(1, 2, 1)
plt.scatter(X_test["Alpha"], y_test["Cl"], label="Actual")
plt.scatter(X_test["Alpha"], y_pred[:, 0], label="Predicted")
plt.title("Cl Prediction")
plt.xlabel("Alpha")
plt.ylabel("Cl")
plt.legend()

# Cd plot
plt.subplot(1, 2, 2)
plt.scatter(X_test["Alpha"], y_test["Cd"], label="Actual")
plt.scatter(X_test["Alpha"], y_pred[:, 1], label="Predicted")
plt.title("Cd Prediction")
plt.xlabel("Alpha")
plt.ylabel("Cd")
plt.legend()

plt.show()
print("\nFeature Importance (Cl model):")
importances = model.estimators_[0].feature_importances_

for name, val in zip(X.columns, importances):
    print(f"{name}: {val:.4f}")


# Predict for New Input

new_data = pd.DataFrame([{
    "Alpha": 5,
    "reynolds": 2000000,
    "max_camber_pct": 4,
    "camber_pos_pct": 40,
    "max_thickness_pct": 12
}])

prediction = model.predict(new_data)

print("\nNew Input Prediction:")
print("Cl:", prediction[0][0])
print("Cd:", prediction[0][1])

match = df[
    (df["Alpha"] == 5) &
    (df["reynolds"] == 2000000) &
    (df["max_camber_pct"] == 4) &
    (df["camber_pos_pct"] == 40) &
    (df["max_thickness_pct"] == 12)
]

print(match)