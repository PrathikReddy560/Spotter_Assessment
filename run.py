"""Fit on development data and write both submission files without overwriting inputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import FreightModel, market_context


def read_input(folder, name):
    # The emailed files use hyphens. The brief uses underscores.
    for filename in (name, name.replace("_", "-")):
        path = folder / filename
        if path.is_file():
            frame = pd.read_csv(path)
            if "date" in frame:
                frame["date"] = pd.to_datetime(frame.date, errors="raise")
            return frame
    raise FileNotFoundError(f"Missing {name} in {folder}")


def check_loads(frame, labeled=False):
    if frame.load_id.isna().any() or not frame.load_id.is_unique:
        raise ValueError("Missing or duplicate load ID")
    if frame[["pickup", "delivery", "date"]].isna().any().any():
        raise ValueError("Missing location or date")
    if not frame.equipment.isin(["Dry Van", "Reefer", "Flatbed"]).all():
        raise ValueError("Unsupported equipment")
    positive = ["distance", "posted_rate"] if labeled else ["distance"]
    if not np.isfinite(frame[positive]).all().all() or (frame[positive] <= 0).any().any():
        raise ValueError(f"Invalid values in {positive}")


def fill_template(template, loads, values):
    if list(template) != ["load_id", "predicted_rate"]:
        raise ValueError("Unexpected prediction template")
    rates = pd.Series(values, index=loads.load_id)
    if (not rates.index.is_unique or not template.load_id.is_unique
            or set(rates.index) != set(template.load_id)):
        raise ValueError("Template and load IDs do not match one-to-one")
    return template.assign(predicted_rate=template.load_id.map(rates).round(2))


def chart_features(chart, train):
    """Recover the four coordinates from development data, keeping chart inputs intact."""
    features = chart.copy()
    for side in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            column = f"{side}_{axis}"
            lookup = train[[side, column]].drop_duplicates().set_index(side)[column]
            if not lookup.index.is_unique or not chart[side].isin(lookup.index).all():
                raise ValueError(f"Ambiguous or unknown chart {side}")
            features[column] = chart[side].map(lookup)
    features["market_index"] = np.nan
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--evaluate", action="store_true", help="Also run time and city backtests")
    args = parser.parse_args()
    train = read_input(args.data, "train_test.csv")
    future = read_input(args.data, "validation.csv")
    template = read_input(args.data, "validation_predictions_template.csv")
    chart = read_input(args.data, "december_chart_inputs.csv")
    check_loads(train, labeled=True)
    check_loads(future)
    if train.date.max() >= future.date.min():
        raise ValueError("Final prediction dates must follow development dates")
    if args.output.resolve() == args.data.resolve():
        raise ValueError("Keep generated files separate from source data")
    args.output.mkdir(exist_ok=True, parents=True)
    if args.evaluate:
        from evaluate import evaluate
        evaluate(train, future, args.output)

    model = FreightModel().fit(train)
    daily = market_context(future)
    predictions = fill_template(template, future, model.predict(future, daily))
    chart["predicted_rate"] = model.predict(chart_features(chart, train), daily).round(2)
    for frame, filename in [(predictions, "validation_predictions.csv"),
                            (chart, "december_chart_inputs.csv")]:
        if not np.isfinite(frame.predicted_rate).all() or (frame.predicted_rate <= 0).any():
            raise ValueError(f"Invalid predictions in {filename}")
        frame.to_csv(args.output / filename, index=False, date_format="%Y-%m-%d", float_format="%.2f")
    print(f"Refit on {len(train):,} loads, excluding {model.excluded:,} extreme training residuals.")
    print(f"Wrote {len(predictions):,} load predictions and {len(chart)} chart points to {args.output}.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
