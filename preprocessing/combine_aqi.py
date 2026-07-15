"""
Combine all AQI_datasets/{year}/*.xlsx files (wide format: rows=day-of-month,
columns=hour) into a single long-format table.

pip install pandas openpyxl --break-system-packages
"""

import pandas as pd
import glob
import os
import re

INPUT_FOLDER = "../AQI_datasets"   # contains year subfolders: 2021/, 2022/, ...
OUTPUT_FILE = "data/combined_aqi.csv"

STATIONS = ["anand_vihar", "alipur", "punjabi_bagh", "dwarka-sector_8", "mundka"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december",
          "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

def detect_station(filename):
    fname_lower = filename.lower()
    for station in STATIONS:
        if station in fname_lower:
            return station
    return None

def detect_month(filename):
    fname_lower = filename.lower()
    for i, month in enumerate(MONTHS):
        if month in fname_lower:
            return (i % 12) + 1   # handles both full names and abbreviations
    # fallback: look for a standalone month number in the filename
    match = re.search(r"[_-](\d{1,2})[_-]", fname_lower)
    if match:
        return int(match.group(1))
    return None

def reshape_file(filepath, year, month, station):
    df = pd.read_excel(filepath)
    day_col = df.columns[0]
    hour_cols = df.columns[1:]

    rows = []
    for _, row in df.iterrows():
        try:
            day = int(row[day_col])
        except (ValueError, TypeError):
            continue
        for hour_col in hour_cols:
            try:
                hour = int(str(hour_col).split(":")[0])
                timestamp = pd.Timestamp(year=year, month=month, day=day, hour=hour)
            except (ValueError, TypeError):
                continue
            rows.append({"Timestamp": timestamp, "Station": station, "AQI": row[hour_col]})
    return pd.DataFrame(rows)

def main():
    year_folders = [d for d in glob.glob(os.path.join(INPUT_FOLDER, "*")) if os.path.isdir(d)]

    all_dfs = []
    for year_folder in year_folders:
        year = int(os.path.basename(year_folder))
        files = glob.glob(os.path.join(year_folder, "*.xlsx"))

        for f in files:
            fname = os.path.basename(f)
            station = detect_station(fname)
            month = detect_month(fname)

            if station is None or month is None:
                print(f"WARNING: could not parse {f} (station={station}, month={month}), skipping")
                continue

            reshaped = reshape_file(f, year, month, station)
            all_dfs.append(reshaped)

        print(f"Processed year {year}: {len(files)} files")

    combined = pd.concat(all_dfs, ignore_index=True)
    combined = combined.sort_values(["Station", "Timestamp"]).reset_index(drop=True)

    combined.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(combined)} total rows to {OUTPUT_FILE}")
    print(f"Stations found: {combined['Station'].unique()}")
    print(f"Date range: {combined['Timestamp'].min()} to {combined['Timestamp'].max()}")

if __name__ == "__main__":
    main()