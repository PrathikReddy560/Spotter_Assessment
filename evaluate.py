"""Development-only backtests. Final-period data is used solely for a feature audit."""
import numpy as np
import pandas as pd

from model import FreightModel, lanes


def baseline(train, test):
    """Median dollars per mile in each equipment type and training mileage decile."""
    cuts = train.distance.quantile(np.arange(0.1, 1, 0.1)).to_numpy()

    def keys(d):
        return pd.MultiIndex.from_arrays([d.equipment, np.searchsorted(cuts, d.distance)])

    rpm = train.posted_rate / train.distance
    medians = rpm.groupby(keys(train)).median()
    return test.distance.to_numpy() * medians.reindex(keys(test)).fillna(rpm.median()).to_numpy()


def metrics(y, estimate):
    error = np.abs(y - estimate)
    return dict(rows=len(y), mae=error.mean(), median_ae=np.median(error),
                rmse=np.sqrt(np.mean(error**2)), median_ape_pct=100 * np.median(error / y),
                within_5_pct=100 * np.mean(error <= 0.05 * y),
                top_1_pct_error_share=100 * np.sort(error)[-int(np.ceil(len(y) / 100)):].sum()
                / error.sum())


def audit(train, future, output):
    def summary(d):
        return dict(rows=len(d), first=d.date.min(), last=d.date.max(),
                    negative_weight=(d.weight < 0).sum(), missing_weight=d.weight.isna().sum(),
                    missing_market=d.market_index.isna().sum(),
                    new_cities=len((set(d.pickup) | set(d.delivery)) - cities),
                    new_city_rows=(~d.pickup.isin(cities) | ~d.delivery.isin(cities)).sum(),
                    new_lane_rows=(~lanes(d).isin(lanes(train))).sum())

    cities = set(train.pickup) | set(train.delivery)
    pd.DataFrame([summary(train), summary(future)], index=["train", "validation"]).to_csv(
        output / "audit.csv", index_label="split")
    rows = []
    for frame in (train, future):
        for month, g in frame.groupby(frame.date.dt.strftime("%Y-%m")):
            row = {"month": month, "quote_distance_corr": g.quote_signal.corr(g.distance)}
            if "posted_rate" in g:
                row["quote_rpm_corr"] = g.quote_signal.corr(g.posted_rate / g.distance)
            rows.append(row)
    pd.DataFrame(rows).to_csv(output / "drift.csv", index=False, float_format="%.6f")


def evaluate(train, future, output):
    audit(train, future, output)
    results = []
    pooled = {}
    month = train.date.dt.month
    for first in (5, 7, 9):
        history = train[month < first]
        test = train[month.between(first, first + 1)]
        y = test.posted_rate.to_numpy()
        inputs = test.drop(columns="posted_rate")
        model = FreightModel().fit(history)
        forecasts = {
            "median baseline": baseline(history, inputs),
            "no annual terms": FreightModel(season=False).fit(history).predict(inputs),
            "no lane adjustment": model.predict(inputs, use_lane=False),
            "full": model.predict(inputs),
        }
        for name, pred in forecasts.items():
            pooled.setdefault(name, []).append(np.column_stack([y, pred]))
            results.append(dict(window=f"{first:02d}-{first+1:02d}", model=name,
                                train_rows=len(history), **metrics(y, pred)))
    for name, pairs in pooled.items():
        results.append(dict(window="pooled", model=name, **metrics(*np.vstack(pairs).T)))

    # About one in sixteen cities held out, similar to the final share of new endpoints.
    history = train[month < 9]
    cities = sorted(set(history.pickup) | set(history.delivery))
    unseen = np.random.default_rng(42).choice(cities, 4, replace=False)
    touches_city = train.pickup.isin(unseen) | train.delivery.isin(unseen)
    history = train[(month < 9) & ~touches_city]
    test = train[(month >= 9) & touches_city]
    predicted = FreightModel().fit(history).predict(test.drop(columns="posted_rate"))
    results.append(dict(window="city stress", model="full", train_rows=len(history),
                        **metrics(test.posted_rate.to_numpy(), predicted)))
    report = pd.DataFrame(results)
    report.to_csv(output / "metrics.csv", index=False, float_format="%.6f")
    print("Held-out cities:", ", ".join(unseen))
    print(report.round(3).to_string(index=False))
