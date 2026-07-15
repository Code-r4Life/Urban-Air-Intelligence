"""
Batch inference: runs run_pipeline() once per row in a full test dataset,
using a rolling window of prior history for each row (matching how the
pipeline would actually be called live - it always needs recent history,
not a single isolated row, because of the lag/rolling features).

Usage:
    python run_batch_inference.py
"""

import os
import json
import pandas as pd
import numpy as np

import pipeline
from pipeline import run_pipeline, load_imputer

TEST_FILE = "data/final_dataset_test.csv"
STATION = "svspa_campus"
WINDOW_HOURS = 168
OUTPUT_DIR = "notebooks/outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(TEST_FILE, parse_dates=["Timestamp"])
    df = df[df["Station"] == STATION].sort_values("Timestamp").reset_index(drop=True)
    n_rows = len(df)
    print(f"Loaded {n_rows} rows for {STATION}.")

    imputer_bundle = load_imputer(STATION, "attribution_outputs")

    local_fire_scale = np.log1p(df['fire_count_far_upwind']).quantile(0.95)
    if local_fire_scale > 0:
        pipeline.fire_scale = local_fire_scale
        print(f"Overrode fire_scale: {local_fire_scale:.3f}")

    results = []
    errors = []
    json_path = os.path.join(OUTPUT_DIR, "predictions.json")
    txt_path = os.path.join(OUTPUT_DIR, "predictions.txt")
    err_path = os.path.join(OUTPUT_DIR, "errors.json")

    try:
        for i in range(WINDOW_HOURS, n_rows):
            try:
                window = df.iloc[i - WINDOW_HOURS: i + 1].copy()
                cols_present = [c for c in imputer_bundle["cols"] if c in window.columns]
                window.loc[:, cols_present] = imputer_bundle["imputer"].transform(window[cols_present])

                result = run_pipeline(window, STATION, fire_data_available=True, already_imputed=True)
                results.append(result)

                with open(json_path, "w") as f:
                    json.dump(results, f, indent=2, default=str)

                attr, fc = result["attribution"], result["forecast_pm25"]
                print(f"{result['timestamp']} | traffic={attr['traffic_pct']:.2f} "
                      f"biomass={attr['biomass_pct']:.2f} forecast_24h={fc['24h']:.2f}")

            except Exception as e:
                errors.append({"row_index": i, "timestamp": str(df.iloc[i]["Timestamp"]), "error": str(e)})
                with open(err_path, "w") as f:
                    json.dump(errors, f, indent=2)

            if (i - WINDOW_HOURS + 1) % 100 == 0:
                print(f"Processed {i - WINDOW_HOURS + 1} / {n_rows - WINDOW_HOURS}")
    finally:
        with open(txt_path, "w") as f:
            for r in results:
                attr, fc = r["attribution"], r["forecast_pm25"]
                f.write(f"{r['timestamp']} | {r['station']} | traffic={attr['traffic_pct']:.2f} "
                        f"biomass={attr['biomass_pct']:.2f} industrial={attr['industrial_pct']:.2f} "
                        f"voc={attr['solvent_voc_pct']:.2f} confidence={attr['confidence']:.2f} | "
                        f"forecast_1h={fc['1h']:.2f} forecast_24h={fc['24h']:.2f} forecast_48h={fc['48h']:.2f}\n")
        print(f"\nFinished. Predictions: {len(results)}, Errors: {len(errors)}")
        print(f"Saved: {json_path}, {txt_path}" + (f", {err_path}" if errors else ""))


if __name__ == "__main__":
    main()