import os
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# 1. Load the final table
df = pd.read_csv("data/processed/trains_final.csv", dtype={"train_no": str}, parse_dates=["scheduled"])
df["train_no"] = df["train_no"].astype("category")
df["station_code"] = df["station_code"].astype("category")

# 2. Choose the inputs for each model
planning_inputs = ["train_no", "station_code", "month", "weekday", "hour", "distance_km",
                   "airport_km", "visibility_m", "is_fog", "is_dense_fog",
                   "rain_mm", "rain_last_6h",
                   "worst_visibility_so_far", "worst_rain_so_far",
                   "fog_km_so_far", "dense_fog_km_so_far"]
running_inputs = planning_inputs + ["previous_delay"]

# 3. Split by date: learn from the past, test on the future
year = df["scheduled"].dt.year
train = df[year <= 2024]
check = df[year == 2025]
test = df[year == 2026]
print("Rows to learn from:", len(train), " check:", len(check), " test:", len(test))

# 4. The simple guess to beat: the usual delay of that train at that station
usual = train.groupby(["train_no", "station_code"], observed=True)["delay_min"].median().rename("usual_delay").reset_index()
for name, rows in [("2025", check), ("2026", test)]:
    guess = rows.merge(usual, on=["train_no", "station_code"], how="left")["usual_delay"]
    guess = guess.fillna(train["delay_min"].median())
    print(f"Simple guess, {name}: wrong by {mean_absolute_error(rows['delay_min'], guess):.1f} minutes on average")

# 5. Train, test and save both models
os.makedirs("models", exist_ok=True)
for name, inputs in [("planning", planning_inputs), ("running", running_inputs)]:
    model = HistGradientBoostingRegressor(
        loss="absolute_error",              # a few huge delays should not take over
        categorical_features="from_dtype",  # treat train and station as names, not numbers
        max_iter=200,                       # build 200 small trees
        learning_rate=0.06,                 # each tree makes a small correction
        min_samples_leaf=40,                # do not learn from tiny groups
        random_state=0,                     # same result every time
    )
    model.fit(train[inputs], train["delay_min"])
    for period, rows in [("2025", check), ("2026", test)]:
        error = mean_absolute_error(rows["delay_min"], model.predict(rows[inputs]))
        print(f"{name} model, {period}: wrong by {error:.1f} minutes on average")
    joblib.dump(model, f"models/{name}.joblib")
print("Saved both models!")
