"""Generate a synthetic transaction file with the same layout as the real one.

The original data is confidential company data and is not included in this
repository. This script produces a stand-in so the code can be run end to
end. All vendors, amounts and patterns are invented.

    python scripts/generate_sample_data.py --out data/sample_transactions.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

REGIONS = ["AMS", "EMEA", "APJ", "LATAM"]
MODES = ["AIR", "OCEAN", "GROUND", None]
MODE_P = [0.70, 0.15, 0.10, 0.05]  # None = blank mode label

# name, first week index, weekly shipments, mean cost per shipment, trend per week
VENDORS = [
    ("Carrier A", 0, 40, 5200, 0.004),
    ("Carrier B", 0, 30, 4100, -0.002),
    ("Forwarder C", 0, 25, 6100, 0.001),
    ("Forwarder D", 0, 18, 3500, 0.003),
    ("Carrier E", 0, 12, 7600, 0.000),
    ("Forwarder F", 0, 8, 2900, 0.006),
    ("Carrier G", 30, 10, 4500, 0.005),   # short history: skipped by the model
    ("Forwarder H", 45, 6, 3800, 0.000),  # short history: skipped by the model
]


def generate(weeks: int, start: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    week_starts = pd.date_range(start, periods=weeks, freq="W-MON")
    lanes = [(o, d) for o in REGIONS for d in REGIONS if o != d]

    rows = []
    for name, first, shipments, cost, trend in VENDORS:
        lane_p = rng.dirichlet(np.full(len(lanes), 0.4))  # each vendor has a few main lanes
        for i, week in enumerate(week_starts[first:], start=first):
            doy = week.dayofyear
            season = 1 + 0.25 * np.exp(-((doy - 320) / 25) ** 2)   # Q4 peak
            season -= 0.20 * np.exp(-((doy - 5) / 8) ** 2)        # new-year dip
            level = (1 + trend) ** i * season
            if rng.random() < 0.04:  # occasional expedite spikes
                level *= rng.uniform(1.5, 2.5)
            n = rng.poisson(shipments * level)
            for _ in range(n):
                o, d = lanes[rng.choice(len(lanes), p=lane_p)]
                rows.append(
                    {
                        "Date": week + pd.Timedelta(days=int(rng.integers(0, 7))),
                        "Carrier_Forwarder": name,
                        "Mode": MODES[rng.choice(len(MODES), p=MODE_P)],
                        "Origin_Region": o,
                        "Destination_Region": d,
                        "Total Actual": round(float(rng.lognormal(np.log(cost), 0.6)), 2),
                    }
                )
    return pd.DataFrame(rows).sort_values("Date", ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="data/sample_transactions.csv")
    p.add_argument("--weeks", type=int, default=78, help="about 1.5 years, like the original data")
    p.add_argument("--start", default="2023-01-02")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    df = generate(args.weeks, args.start, args.seed)
    df.to_csv(args.out, index=False, date_format="%Y-%m-%d")
    print(f"Wrote {len(df):,} rows to {args.out}")


if __name__ == "__main__":
    main()
