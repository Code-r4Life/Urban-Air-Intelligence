"""
Combine viirs-jpss1_{year}_India.xlsx files into one table, filtered down to
the Punjab/Haryana/Delhi bounding box (west,south,east,north = 74,27,79,31).

pip install pandas openpyxl --break-system-packages
"""

import pandas as pd
import glob
import os

INPUT_FOLDER = "../VIIRS_datasets"
OUTPUT_FILE = "data/combined_fires.csv"

# west, south, east, north
BBOX = {"west": 74, "south": 27, "east": 79, "north": 31}

def main():
    files = glob.glob(os.path.join(INPUT_FOLDER, "*.csv"))

    all_dfs = []
    for f in files:
        df = pd.read_csv(f)
        all_dfs.append(df)
        print(f"Loaded {f}, rows={len(df)}")

    combined = pd.concat(all_dfs, ignore_index=True)

    # Filter to the region relevant to Delhi's air quality
    filtered = combined[
        (combined["longitude"] >= BBOX["west"]) & (combined["longitude"] <= BBOX["east"]) &
        (combined["latitude"] >= BBOX["south"]) & (combined["latitude"] <= BBOX["north"])
    ].copy()

    filtered["acq_date"] = pd.to_datetime(filtered["acq_date"], errors="coerce")
    filtered = filtered.sort_values("acq_date").reset_index(drop=True)

    filtered.to_csv(OUTPUT_FILE, index=False)
    print(f"\nBefore region filter: {len(combined)} rows")
    print(f"After region filter (Punjab/Haryana/Delhi): {len(filtered)} rows")
    print(f"Saved to {OUTPUT_FILE}")
    print(f"Date range: {filtered['acq_date'].min()} to {filtered['acq_date'].max()}")

if __name__ == "__main__":
    main()