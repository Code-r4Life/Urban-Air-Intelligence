"""
Combine all CAAQMS_datasets files (one file per station per year, already
long-format with a Timestamp column) into a single table with a Station column.

pip install pandas openpyxl --break-system-packages
"""

import pandas as pd
import glob
import os
import re

INPUT_FOLDER = "../CAAQMS_datasets"
OUTPUT_FILE = "data/combined_caaqms.csv"

# Add/adjust names to exactly match what appears in your filenames
STATIONS = ["anand_vihar", "alipur", "punjabi_bagh", "dwarka-sector_8", "mundka"]

def detect_station(filename):
    fname_lower = filename.lower()
    for station in STATIONS:
        if station in fname_lower:
            return station
    return None

def main():
    files = glob.glob(os.path.join(INPUT_FOLDER, "*.xlsx")) + \
            glob.glob(os.path.join(INPUT_FOLDER, "*.csv"))

    all_dfs = []
    for f in files:
        station = detect_station(os.path.basename(f))
        if station is None:
            print(f"WARNING: could not detect station for {f}, skipping")
            continue

        if f.endswith(".xlsx"):
            df = pd.read_excel(f)
        else:
            df = pd.read_csv(f)

        df["Station"] = station
        all_dfs.append(df)
        print(f"Loaded {f} -> station={station}, rows={len(df)}")

    combined = pd.concat(all_dfs, ignore_index=True)
    combined["Timestamp"] = pd.to_datetime(combined["Timestamp"], errors="coerce")
    combined = combined.sort_values(["Station", "Timestamp"]).reset_index(drop=True)

    combined.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved {len(combined)} total rows to {OUTPUT_FILE}")
    print(f"Stations found: {combined['Station'].unique()}")
    print(f"Date range: {combined['Timestamp'].min()} to {combined['Timestamp'].max()}")

if __name__ == "__main__":
    main()