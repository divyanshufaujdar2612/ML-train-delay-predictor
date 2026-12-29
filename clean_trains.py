import os
import pandas as pd

# 1. Load the four files into one table
trains = ["12951", "12301", "12004", "12624"]
tables = []
for train in trains:
    tables.append(pd.read_csv(f"data/trains/{train}.csv", dtype={"train_no": str, "platform": str}))
df = pd.concat(tables)
print("Rows at the start:", len(df))

# 2. Turn the date and time text into real timestamps
time_format = "%d %b %Y %H:%M"      # looks like: 12 Jan 2020 08:49
df["scheduled"] = pd.to_datetime(df["sch_arrival_date"] + " " + df["sch_arrival"], format=time_format)
df["actual"] = pd.to_datetime(df["act_arrival_date"] + " " + df["act_arrival"], format=time_format)

# 3. Calculate the delay in minutes (negative means early)
df["delay_min"] = (df["actual"] - df["scheduled"]).dt.total_seconds() / 60

# 4. Keep only stops where the train halts and the station reported a time
df = df[df["halts_here"] == 1]
df = df[df["reported"] == 1]
print("After keeping reported stops:", len(df))

# 5. Remove the first station, because a train does not "arrive" there
first_station = {"12951": "MMCT", "12301": "HWH", "12004": "NDLS", "12624": "TVC"}
df = df[df["station_code"] != df["train_no"].map(first_station)]
print("After removing first stations:", len(df))

# 6. Remove delays that must be mistakes
df = df[df["delay_min"] > -61]      # more than 1 hour early
df = df[df["delay_min"] < 1380]     # 23 hours or more late: probably a wrong date

# The file leaves its own delay blank when a train is on time or early.
# If it is blank but the train looks late, the row is wrong.
wrong = df["delay_arrival_min"].isna() & (df["delay_min"] > 5)
df = df[~wrong]
print("After removing mistakes:", len(df))

# 7. Allahabad was renamed Prayagraj, so use one code for both
df["station_code"] = df["station_code"].replace("ALD", "PRYJ")

# 8. Remove repeated rows, keeping the latest report
df = df.sort_values("reported_at")
df = df.drop_duplicates(["train_no", "date", "station_code"], keep="last")
print("After removing repeats:", len(df))

# 9. Add inputs for the model
df["month"] = df["scheduled"].dt.month
df["weekday"] = df["scheduled"].dt.dayofweek     # 0 = Monday
df["hour"] = df["scheduled"].dt.hour

# 10. Save the columns we need
df = df[["train_no", "date", "station_code", "scheduled", "actual",
         "month", "weekday", "hour", "delay_min"]]
df = df.sort_values(["train_no", "scheduled"])
os.makedirs("data/processed", exist_ok=True)
df.to_csv("data/processed/trains_clean.csv", index=False)
print("Saved! Typical delay for each train:")
print(df.groupby("train_no")["delay_min"].median())
