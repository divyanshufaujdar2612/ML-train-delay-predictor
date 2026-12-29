import pandas as pd
import joblib
import streamlit as st

# 1. Load the forest and the train data
forest = joblib.load("forest.joblib")
data = pd.read_csv("data/processed/trains_final.csv")
data = data[data["date"] >= "2026-08-01"]     # only stations used recently

# 2. Ask the questions
st.title("Train Delay Predictor")
train = st.selectbox("Which train?", [12004, 12301, 12624, 12951])
route = data[data["train_no"] == train].sort_values("distance_km")
station = st.selectbox("Next station?", route["station_code"].unique()[1:])     # skip the first stop
date = st.date_input("Date at that station")
delay = st.number_input("Minutes late at the previous station", -60, 300, 0)
visibility = st.number_input("Visibility in metres (below 1000 is fog)", 0, 10000, 4000)
fog_km = st.number_input("Km of fog so far", 0, 1000, 0)
rain = st.number_input("Rain in the last 6 hours (mm)", 0, 200, 0)

# 3. Take one old row of this station, and put the new answers in it
row = route[route["station_code"] == station].tail(1).copy()
row["month"] = date.month
row["weekday"] = date.weekday()
row["previous_delay"] = delay
row["visibility_m"] = visibility
row["worst_visibility_so_far"] = visibility
if fog_km > 0:     # it was foggy earlier on the journey
    row["worst_visibility_so_far"] = min(visibility, 600)
row["is_fog"] = int(visibility < 1000)
row["is_dense_fog"] = int(visibility < 200)
row["fog_km_so_far"] = fog_km
row["dense_fog_km_so_far"] = fog_km * int(visibility < 200)
row["rain_mm"] = rain / 6
row["rain_last_6h"] = rain
row["worst_rain_so_far"] = rain

# 4. Predict
if st.button("Predict"):
    minutes = round(forest.predict(row[forest.feature_names_in_])[0])
    st.success(f"Expected delay at {station}: {minutes} minutes")
