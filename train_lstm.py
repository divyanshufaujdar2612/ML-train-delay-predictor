import sys
sys.modules["pyarrow"] = None     # skip pyarrow: it crashes TensorFlow on this Mac

import numpy as np
import pandas as pd
import joblib
import keras
from sklearn.metrics import r2_score

keras.utils.set_random_seed(0)

# 1. Load the data (2026 is left out, it is for the final test)
data = pd.read_csv("data/processed/trains_final.csv")
data = data[data["date"] < "2026-01-01"]
train = data[data["date"] < "2025-01-01"]

# 2. Choose what the model is allowed to look at
inputs = [
    "train_no", "distance_km", "month", "weekday", "hour",
    "airport_km", "visibility_m", "is_fog", "is_dense_fog",
    "rain_mm", "rain_last_6h",
    "worst_visibility_so_far", "worst_rain_so_far",
    "fog_km_so_far", "dense_fog_km_so_far",
    "previous_delay",
]

# 3. Bring all clues to a similar size. 0 now means "normal", so blanks become 0
average = train[inputs].mean()
spread = train[inputs].std()
scaled = ((data[inputs] - average) / spread).fillna(0)

# 4. Give every row a trip number and a stop number, then put it in its place
trip = data.groupby(["date", "train_no"]).ngroup()
stop = data.groupby(["date", "train_no"]).cumcount()
total = trip.max() + 1

clues = np.zeros((total, 19, len(inputs)))
delays = np.zeros((total, 19, 1))
is_real = np.zeros((total, 19))

clues[trip, stop] = scaled
delays[trip, stop, 0] = data["delay_min"] / 60     # in hours
is_real[trip, stop] = 1

# 5. Make the LSTM and let it learn from the trips before 2025
model = keras.Sequential([
    keras.layers.LSTM(64, return_sequences=True),
    keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mae")

old = trip[data["date"] < "2025-01-01"].max() + 1     # trips are numbered by date
model.fit(clues[:old], delays[:old], sample_weight=is_real[:old], epochs=20, verbose=2)

# 6. Predict the 2025 delays and see how wrong we are
data["prediction"] = model.predict(clues, verbose=0)[trip, stop, 0] * 60
check = data[data["date"] >= "2025-01-01"]
error = (check["delay_min"] - check["prediction"]).abs().mean()
print("On average we are wrong by", round(error, 2), "minutes")
print("R2 score:", round(r2_score(check["delay_min"], check["prediction"]), 2))

# 7. Save the model, and the numbers from step 3 that it needs
model.save("lstm.keras")
joblib.dump({"inputs": inputs, "average": average, "spread": spread}, "lstm_numbers.joblib")
