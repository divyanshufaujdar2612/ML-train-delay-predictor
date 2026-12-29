import os
import pandas as pd

# Airports that have reports for most hours since 2020
airports = ["VIDP", "VILK", "VEPT", "VEGY", "VEBN", "VERC", "VECC", "VIJP",
            "VAID", "VAUD", "VAAH", "VABO", "VASU", "VABB",
            "VOMM", "VOTP", "VOTR", "VOCB", "VOCL", "VOCI", "VOTV"]

# 1. Load all the airport files into one table ("M" means missing)
tables = []
for airport in airports:
    tables.append(pd.read_csv(f"data/fog/{airport}.csv", na_values="M", low_memory=False))
df = pd.concat(tables)
print("Reports at the start:", len(df))

# 2. Turn the time text into a real timestamp, and cut it down to the hour
df["time"] = pd.to_datetime(df["valid"])
df["hour"] = df["time"].dt.floor("h")        # 08:30 becomes 08:00

# 3. Convert visibility from miles to metres
df["visibility_m"] = df["vsby"] * 1609
df = df.dropna(subset=["visibility_m"])
print("After removing missing visibility:", len(df))

# 4. Mark the reports that mention any kind of fog
df["fog_code"] = df["wxcodes"].fillna("").str.contains("FG").astype(int)

# 5. Make one row per airport per hour, keeping the worst visibility
hourly = df.groupby(["station", "hour"]).agg(
    visibility_m=("visibility_m", "min"),
    fog_code=("fog_code", "max"),
).reset_index()
print("Hours after grouping:", len(hourly))

# 6. Fog means a fog code AND visibility under 1000 m. Dense means under 200 m.
hourly["is_fog"] = ((hourly["fog_code"] == 1) & (hourly["visibility_m"] < 1000)).astype(int)
hourly["is_dense_fog"] = ((hourly["fog_code"] == 1) & (hourly["visibility_m"] < 200)).astype(int)

# 7. Save
hourly["visibility_m"] = hourly["visibility_m"].round()
hourly = hourly.rename(columns={"station": "airport"})
hourly = hourly[["airport", "hour", "visibility_m", "is_fog", "is_dense_fog"]]
os.makedirs("data/processed", exist_ok=True)
hourly.to_csv("data/processed/fog_hourly.csv", index=False)
print("Saved! Hours of fog at each airport:")
print(hourly.groupby("airport")[["is_fog", "is_dense_fog"]].sum())
