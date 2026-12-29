import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

# 1. Load the data and fill the blanks
data = pd.read_csv("data/processed/trains_final.csv")
data = data.fillna(-999)

# 2. Choose what the model is allowed to look at
inputs = [
    "train_no", "distance_km", "month", "weekday", "hour",
    "airport_km", "visibility_m", "is_fog", "is_dense_fog",
    "rain_mm", "rain_last_6h",
    "worst_visibility_so_far", "worst_rain_so_far",
    "fog_km_so_far", "dense_fog_km_so_far",
    "previous_delay",
]

# 3. Old trips are for learning, 2025 trips are for checking
train = data[data["date"] < "2025-01-01"]
check = data[(data["date"] >= "2025-01-01") & (data["date"] < "2026-01-01")]

# 4. Make 200 small trees, each one fixing the mistakes of the ones before it
boosting = HistGradientBoostingRegressor(
    loss="absolute_error",
    max_iter=200,
    learning_rate=0.1,
    min_samples_leaf=40,
    early_stopping=False,
    random_state=0,
)
boosting.fit(train[inputs], train["delay_min"])

# 5. Predict the 2025 delays and see how wrong we are
prediction = boosting.predict(check[inputs])
error = (check["delay_min"] - prediction).abs().mean()
print("On average we are wrong by", round(error, 2), "minutes")
print("R2 score:", round(r2_score(check["delay_min"], prediction), 2))

# 6. Save the model
joblib.dump(boosting, "boosting.joblib")
