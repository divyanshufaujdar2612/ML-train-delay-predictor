import pandas as pd

# 1. Load the clean trains, the fog and the station lists
trains = pd.read_csv("data/processed/trains_clean.csv", dtype={"train_no": str}, parse_dates=["scheduled"])
fog = pd.read_csv("data/processed/fog_hourly.csv", parse_dates=["hour"])
airports = pd.read_csv("data/station_airport.csv")
rain_areas = pd.read_csv("data/station_rain_cells.csv")[["station_code", "cell"]]
print("Train stops at the start:", len(trains))

# 2. Find how far each station is from the start of the train's route
tables = []
for train in ["12951", "12301", "12004", "12624"]:
    tables.append(pd.read_csv(f"data/trains/{train}.csv", dtype={"train_no": str, "platform": str}))
raw = pd.concat(tables)
raw["station_code"] = raw["station_code"].replace("ALD", "PRYJ")
distances = raw.groupby(["train_no", "station_code"])["distance_km"].median().reset_index()
trains = trains.merge(distances, on=["train_no", "station_code"], how="left")

# 3. Load the rain files, and add up the last 6 hours for each area
tables = []
for cell in rain_areas["cell"].unique():
    rain = pd.read_csv(f"data/rain/{cell}.csv", parse_dates=["time"])
    rain["cell"] = cell
    rain["rain_last_6h"] = rain["rain_mm"].rolling(6).sum().round(1)
    tables.append(rain)
rain = pd.concat(tables)

# 4. Add the fog and rain at each stop, in its scheduled hour
trains["weather_hour"] = trains["scheduled"].dt.floor("h")
fog = fog.rename(columns={"hour": "weather_hour"})
rain = rain.rename(columns={"time": "weather_hour"})
trains = trains.merge(airports, on="station_code", how="left")
trains = trains.merge(rain_areas, on="station_code", how="left")
trains = trains.merge(fog, on=["airport", "weather_hour"], how="left")
trains = trains.merge(rain, on=["cell", "weather_hour"], how="left")

# 5. Put each journey's stops in order. One journey = one train on one date.
trains = trains.sort_values(["train_no", "date", "scheduled"])
journey = ["train_no", "date"]

# 6. How bad has the weather been so far on this journey?
trains["worst_visibility_so_far"] = trains.groupby(journey)["visibility_m"].cummin()
trains["worst_visibility_so_far"] = trains.groupby(journey)["worst_visibility_so_far"].ffill()
trains["worst_rain_so_far"] = trains.groupby(journey)["rain_last_6h"].cummax()

# 7. How many kilometres of fog has the train come through?
# leg_km is the distance from the previous stop to this one
trains["leg_km"] = trains.groupby(journey)["distance_km"].diff()
trains["leg_km"] = trains["leg_km"].fillna(trains["distance_km"])      # first stop: distance from the start

for fog_type in ["fog", "dense_fog"]:
    here = trains["is_" + fog_type].fillna(0)                          # 1 = foggy, 0 = not foggy or unknown
    before = here.groupby([trains["train_no"], trains["date"]]).shift(1).fillna(here)
    trains["leg_fog_km"] = trains["leg_km"] * (here + before) / 2      # foggy at one end = half the leg
    trains[fog_type + "_km_so_far"] = trains.groupby(journey)["leg_fog_km"].cumsum().round(1)

# 8. How late was the train at the stop before this one?
trains["previous_delay"] = trains.groupby(journey)["delay_min"].shift(1)

# 9. Check and save
trains = trains.drop(columns=["leg_fog_km", "cell"])
print("Train stops after joining:", len(trains))
print("Blank values in each new column:")
print(trains[["visibility_m", "rain_mm", "worst_visibility_so_far", "previous_delay"]].isna().sum())
trains.to_csv("data/processed/trains_final.csv", index=False)
print("Saved!")
