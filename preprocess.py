import xarray as xr
import pandas as pd
import numpy as np

print("Opening temperature/wind dataset...")

# Instant variables (weather)
ds_main = xr.open_dataset(
    "india_weather.grib",
    engine="cfgrib",
    backend_kwargs={"filter_by_keys": {"stepType": "instant"}}
)

print("Opening rainfall dataset...")

# Accumulated precipitation
ds_rain = xr.open_dataset(
    "india_weather.grib",
    engine="cfgrib",
    backend_kwargs={"filter_by_keys": {"stepType": "accum"}}
)

# -------------------------
# FIX ERA5 LONGITUDE SYSTEM
# ERA5 uses 0–360 degrees
# Chennai: 80E -> 280
# -------------------------

LAT = 13.0
LON = 280.0   # <-- CRITICAL FIX

print("Selecting Chennai location...")

point_main = ds_main.sel(latitude=LAT, longitude=LON, method="nearest")
point_rain = ds_rain.sel(latitude=LAT, longitude=LON, method="nearest")

# convert to dataframe
df_main = point_main.to_dataframe().reset_index()
df_rain = point_rain.to_dataframe().reset_index()

# keep needed columns
df_main = df_main[["time","t2m","sp","u10","v10"]]
df_rain = df_rain[["time","tp"]]

# -------------------------
# ERA5 RAINFALL TIME SHIFT
# precipitation is previous hour accumulation
# -------------------------
df_rain["time"] = pd.to_datetime(df_rain["time"]) + pd.Timedelta(hours=1)
df_main["time"] = pd.to_datetime(df_main["time"])

# merge weather + rainfall
df = pd.merge_asof(
    df_main.sort_values("time"),
    df_rain.sort_values("time"),
    on="time",
    direction="nearest",
    tolerance=pd.Timedelta("2h")
)

# clean
df = df.dropna()

# unit conversion
df["tp"] = df["tp"] * 1000        # meters → mm
df["t2m"] = df["t2m"] - 273.15    # Kelvin → Celsius

# date
df["date"] = df["time"].dt.date

print("Creating daily dataset...")

daily = df.groupby("date").agg({
    "t2m":"mean",
    "sp":"mean",
    "u10":"mean",
    "v10":"mean",
    "tp":"sum"
}).reset_index()

print("Daily dataset size:", daily.shape)

# Physics feature (SMTGN)
daily["WTI"] = np.sqrt(daily["u10"]**2 + daily["v10"]**2)

# ML dataset
X = daily[["t2m","sp","u10","v10","WTI"]]
y = daily[["tp"]]

X.to_csv("X.csv", index=False)
y.to_csv("y.csv", index=False)

print("SUCCESS 🎉")
print("Samples:", len(X))
print("viraj")

