import pandas as pd
import joblib
from sklearn.tree import DecisionTreeRegressor

# 1. Load the data and fill the blanks
data = pd.read_csv("data/processed/trains_final.csv")
data = data.fillna(-999)

# 2. Choose what the tree is allowed to look at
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

# 4. Make the tree and let it learn
tree = DecisionTreeRegressor(criterion="absolute_error", max_depth=12, min_samples_leaf=40)
tree.fit(train[inputs], train["delay_min"])

# 5. Predict the 2025 delays and see how wrong we are
prediction = tree.predict(check[inputs])
error = (check["delay_min"] - prediction).abs().mean()
print("On average we are wrong by", round(error, 2), "minutes")

# 6. Save the tree
joblib.dump(tree, "tree.joblib")
