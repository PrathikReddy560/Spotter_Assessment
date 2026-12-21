"""Predict a positive price by estimating log dollars per mile."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer


def lanes(frame):
    return frame.pickup + " → " + frame.delivery


def market_context(frame):
    """Only input features from the same date, never prices or other dates."""
    means = frame.groupby("date").market_index.mean()
    if means.isna().any():
        raise ValueError("A date has no market observations")
    return means


def geography(frame):
    # Keep the basis bounded for coordinates outside the training footprint.
    def point(side):
        lat = (frame[f"{side}_lat"] - 36) / 9
        lon = (frame[f"{side}_lon"] + 95) / 27
        return np.column_stack([lat, lon]).clip(-1, 1)

    origin, destination = point("pickup"), point("delivery")
    poly = PolynomialFeatures(5, include_bias=False)
    return np.column_stack([poly.fit_transform(p) for p in
                            (origin, destination, (origin + destination) / 2)])


class FreightModel:
    def __init__(self, season=True, lane_prior=2):
        self.season = season
        self.lane_prior = lane_prior
        self.splines = SplineTransformer(n_knots=12, include_bias=False,
                                         extrapolation="constant")

    def _features(self, df, daily, fit=False):
        weight = df.weight.abs().fillna(df.equipment.map(self.weights))
        continuous = np.column_stack([np.log(df.distance), weight])
        curves = (self.splines.fit_transform(continuous) if fit
                  else self.splines.transform(continuous))
        market = df.date.map(daily)
        deviation = df.market_index.fillna(market) - market
        date = df.date.dt
        time = (df.date - self.start).dt.days / 365.25
        week = 2 * np.pi * date.dayofweek / 7
        quarter = np.where(date.month % 3 == 0, date.day / date.days_in_month, 0)
        equipment = np.column_stack([df.equipment == "Reefer", df.equipment == "Flatbed"])
        features = [time, market, deviation, np.sin(week), np.cos(week),
                    equipment, quarter, quarter[:, None] * equipment,
                    curves, geography(df)]
        if self.season:
            features.extend([np.sin(2 * np.pi * time), np.cos(2 * np.pi * time)])
        return np.column_stack(features)

    def fit(self, train):
        self.start = train.date.min()
        self.weights = train.weight.abs().groupby(train.equipment).median()
        x = self._features(train, market_context(train), fit=True)
        y = np.log(train.posted_rate / train.distance).to_numpy()
        # A preliminary global fit flags extreme price mismatches on training rows only.
        pilot = Ridge(alpha=2).fit(x, y)
        keep = np.abs(y - pilot.predict(x)) < np.log(1.5)
        self.excluded = int((~keep).sum())
        self.reg = Ridge(alpha=0.1).fit(x[keep], y[keep])
        residual = pd.Series(y[keep] - self.reg.predict(x[keep]), index=train.index[keep])
        grouped = residual.groupby(lanes(train)).agg(["sum", "size"])
        self.adjustment = grouped["sum"] / (grouped["size"] + self.lane_prior)
        return self

    def predict(self, df, daily=None, use_lane=True):
        daily = market_context(df) if daily is None else daily
        log_rpm = self.reg.predict(self._features(df, daily))
        if use_lane:
            log_rpm += lanes(df).map(self.adjustment).fillna(0).to_numpy()
        return np.exp(log_rpm) * df.distance.to_numpy()
