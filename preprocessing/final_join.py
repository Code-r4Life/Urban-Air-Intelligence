"""
Final join: CAAQMS (primary) + AQI (optional label) + fire proximity features.
Outputs one row per station-hour, model-ready.
"""

import pandas as pd
import numpy as np

# Approximate station coordinates - VERIFY these against CPCB station metadata
STATIONS = {
    "anand_vihar": (28.647622, 77.3158090),
    "alipur": (28.815329, 77.153010),
    "punjabi_bagh": (28.674045, 77.131023),
    "dwarka-sector_8": (28.5710274, 77.0719006),
    "mundka": (28.684678, 77.076574),
}

RADIUS_BANDS_KM = {"near": 150, "far": 300}  # far band catches Punjab stubble fires
UPWIND_TOLERANCE_DEG = 60  # how close bearing must match wind direction to count as "upwind"

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def bearing_deg(lat1, lon1, lat2, lon2):
    """Bearing from point 1 to point 2, in degrees (0=North, clockwise)."""
    lat1, lat2 = np.radians(lat1), np.radians(lat2)
    dlon = np.radians(lon2 - lon1)
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1)*np.sin(lat2) - np.sin(lat1)*np.cos(lat2)*np.cos(dlon)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360

def angle_diff(a, b):
    return np.minimum(np.abs(a - b), 360 - np.abs(a - b))

def main():
    caaqms = pd.read_csv("data/combined_caaqms.csv", parse_dates=["Timestamp"])
    aqi = pd.read_csv("data/combined_aqi.csv", parse_dates=["Timestamp"])
    fires = pd.read_csv("data/combined_fires.csv", parse_dates=["acq_date"])

    # 1. Merge CAAQMS + AQI on Station + Timestamp
    merged = pd.merge(caaqms, aqi, on=["Station", "Timestamp"], how="left")
    merged["date"] = merged["Timestamp"].dt.date

    # Daily average wind direction per station (fires are daily-resolution, so
    # we can't align per-hour; this is a reasonable simplification)
    daily_wd = merged.groupby(["Station", "date"])["WD (deg)"].mean().reset_index()
    daily_wd.columns = ["Station", "date", "WD_daily_avg"]

    # 2. Compute daily fire features per station: count/FRP per radius band,
    #    plus an upwind-only version using bearing vs wind direction
    fires["date"] = fires["acq_date"].dt.date
    fire_features = []
    for date, group in fires.groupby("date"):
        for station, (lat, lon) in STATIONS.items():
            dist = haversine_km(lat, lon, group["latitude"].values, group["longitude"].values)
            bearing = bearing_deg(lat, lon, group["latitude"].values, group["longitude"].values)

            wd_row = daily_wd[(daily_wd["Station"] == station) & (daily_wd["date"] == date)]
            wd = wd_row["WD_daily_avg"].values[0] if len(wd_row) and not pd.isna(wd_row["WD_daily_avg"].values[0]) else None
            is_upwind = angle_diff(bearing, wd) <= UPWIND_TOLERANCE_DEG if wd is not None else np.zeros(len(group), dtype=bool)

            row = {"date": date, "Station": station}
            for band_name, radius in RADIUS_BANDS_KM.items():
                within = dist <= radius
                row[f"fire_count_{band_name}"] = within.sum()
                row[f"fire_frp_{band_name}"] = group["frp"].values[within].sum()
                upwind_within = within & is_upwind
                row[f"fire_count_{band_name}_upwind"] = upwind_within.sum()
                row[f"fire_frp_{band_name}_upwind"] = group["frp"].values[upwind_within].sum()
            fire_features.append(row)
    fire_df = pd.DataFrame(fire_features)

    # 3. Merge fire features onto main table (by date + station)
    final = pd.merge(merged, fire_df, on=["date", "Station"], how="left")
    fire_cols = [c for c in final.columns if c.startswith("fire_")]
    final[fire_cols] = final[fire_cols].fillna(0)
    final = final.drop(columns=["date"])

    final.to_csv("data/final_dataset.csv", index=False)
    print(f"Saved final_dataset.csv: {len(final)} rows, {len(final.columns)} cols")
    print(final.columns.tolist())

if __name__ == "__main__":
    main()