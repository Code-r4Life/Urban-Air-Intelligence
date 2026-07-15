"""
Combine all AQI .xlsx files inside test/ into one long-format CSV.

Expected filename example:
aqi_hourly_station_level_svspa_campus,_barrackpore_-_wbpcb_2025_April_barrackpore_2025.xlsx
"""

import os
import glob
import re
import pandas as pd

INPUT_FOLDER = "test_data"
OUTPUT_FILE = "data/combined_aqi_test.csv"

MONTH_MAP = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


def parse_filename(filename):
    """
    Extract station, year and month from filename.

    Example:
    aqi_hourly_station_level_svspa_campus,_barrackpore_-_wbpcb_2025_April_barrackpore_2025.xlsx

    Returns:
        station = svspa_campus
        year = 2025
        month = 4
    """

    fname = os.path.basename(filename)

    pattern = (
        r"aqi_hourly_station_level_"
        r"(.*?),_"          # station
        r".*?_-_.*?_"       # skip city + board
        r"(\d{4})_"         # year
        r"([A-Za-z]+)"      # month
    )

    match = re.search(pattern, fname, re.IGNORECASE)

    if match is None:
        raise ValueError(f"Could not parse filename:\n{fname}")

    station = match.group(1).strip().lower()
    year = int(match.group(2))
    month_name = match.group(3).lower()

    if month_name not in MONTH_MAP:
        raise ValueError(f"Unknown month '{month_name}'")

    month = MONTH_MAP[month_name]

    return station, year, month


def reshape_file(filepath, station, year, month):

    df = pd.read_excel(filepath)

    day_col = df.columns[0]
    hour_cols = df.columns[1:]

    rows = []
    for _, row in df.iterrows():
        try:
            day = int(row[day_col])
        except Exception:
            continue
        for hour_col in hour_cols:
            try:
                hour = int(str(hour_col).split(":")[0])
                timestamp = pd.Timestamp(year=year, month=month, day=day, hour=hour)
            except Exception:
                continue

            rows.append({"Timestamp": timestamp, "Station": station, "AQI": row[hour_col]})

    return pd.DataFrame(rows)


def main():
    files = sorted(glob.glob(os.path.join(INPUT_FOLDER, "*.xlsx")))
    print(f"Found {len(files)} AQI files.\n")

    all_dfs = []
    for filepath in files:
        station, year, month = parse_filename(filepath)
        print(
            f"{os.path.basename(filepath)}"
            f" -> station={station}, year={year}, month={month}"
        )

        reshaped = reshape_file(filepath, station, year, month)
        all_dfs.append(reshaped)

    combined = pd.concat(all_dfs, ignore_index=True)

    combined = combined.sort_values(["Station", "Timestamp"]).reset_index(drop=True)
    combined.to_csv(OUTPUT_FILE, index=False)

    print("\nDone.")
    print(f"Saved : {OUTPUT_FILE}")
    print(f"Rows  : {len(combined)}")
    print(f"Date Range : {combined['Timestamp'].min()} -> {combined['Timestamp'].max()}")
    print(f"Stations : {combined['Station'].unique()}")


if __name__ == "__main__":
    main()