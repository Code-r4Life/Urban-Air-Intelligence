"""
Combine viirs-jpss1_2025_India.csv into one table, filtered down to
the required bounding box.

Also restores the old VIIRS column names expected by the training pipeline.

brightness  -> bright_ti4
bright_t31 -> bright_ti5

pip install pandas openpyxl --break-system-packages
"""

import pandas as pd
import os

INPUT_FILE = os.path.join("test_data", "viirs-jpss1_2025_India.csv")
OUTPUT_FILE = "data/combined_fires_test.csv"

# west, south, east, north
BBOX = {"west": 85, "south": 20, "east": 92, "north": 26}

def main():

    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {INPUT_FILE}, rows={len(df)}")

    # -------------------------------------------------------
    # Restore legacy column names used during training
    # -------------------------------------------------------
    rename_map = {}

    if "brightness" in df.columns:
        rename_map["brightness"] = "bright_ti4"

    if "bright_t31" in df.columns:
        rename_map["bright_t31"] = "bright_ti5"

    if rename_map:
        df = df.rename(columns=rename_map)
        print("Renamed VIIRS columns:")
        for old, new in rename_map.items():
            print(f"  {old} -> {new}")

    # -------------------------------------------------------
    # Filter to region of interest
    # -------------------------------------------------------
    filtered = df[
        (df["longitude"] >= BBOX["west"]) &
        (df["longitude"] <= BBOX["east"]) &
        (df["latitude"] >= BBOX["south"]) &
        (df["latitude"] <= BBOX["north"])
    ].copy()

    filtered["acq_date"] = pd.to_datetime(filtered["acq_date"], errors="coerce")

    filtered = filtered.sort_values("acq_date").reset_index(drop=True)

    filtered.to_csv(OUTPUT_FILE, index=False)

    print(f"\nBefore region filter: {len(df)} rows")
    print(f"After region filter: {len(filtered)} rows")
    print(f"Saved to {OUTPUT_FILE}")
    print(f"Date range: {filtered['acq_date'].min()} to {filtered['acq_date'].max()}")

if __name__ == "__main__":
    main()