"""Small synthetic tests, runnable without the candidate data."""
import unittest

import numpy as np
import pandas as pd

from model import FreightModel, market_context
from run import chart_features, check_loads, fill_template


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(4)
        n = 240
        miles = rng.uniform(100, 1600, n)
        cls.train = pd.DataFrame({
            "load_id": [f"T{i}" for i in range(n)],
            "date": pd.date_range("2025-01-01", periods=n // 4).repeat(4),
            "pickup": "A", "delivery": "B",
            "pickup_lat": 40., "pickup_lon": -80.,
            "delivery_lat": 32., "delivery_lon": -88.,
            "distance": miles, "weight": rng.uniform(15000, 45000, n),
            "equipment": np.resize(["Dry Van", "Reefer", "Flatbed"], n),
            "market_index": rng.normal(1, 0.05, n),
            "posted_rate": miles * rng.normal(2, 0.03, n),
        })
        cls.train.loc[0, "posted_rate"] *= 5
        cls.model = FreightModel().fit(cls.train)
        cls.batch = cls.train.tail(8).drop(columns="posted_rate").copy()
        cls.batch["date"] += pd.Timedelta(days=62)

    def test_training_outlier_and_missing_values(self):
        self.assertEqual(self.model.excluded, 1)
        batch = self.batch.copy()
        batch.iloc[0, batch.columns.get_loc("market_index")] = np.nan
        batch.iloc[1, batch.columns.get_loc("weight")] = np.nan
        pred = self.model.predict(batch)
        self.assertTrue(np.isfinite(pred).all() and (pred > 0).all())
        np.testing.assert_allclose(pred, self.model.predict(batch.assign(weight=-batch.weight)))

    def test_unseen_lane_uses_global_prediction(self):
        batch = self.batch.assign(pickup="C", pickup_lat=35)
        np.testing.assert_allclose(self.model.predict(batch),
                                   self.model.predict(batch, use_lane=False))

    def test_no_id_quote_or_cross_day_effect(self):
        changed = self.batch.assign(load_id="unused", quote_signal=1e6)
        changed.loc[changed.date == changed.date.max(), "market_index"] += 1
        np.testing.assert_allclose(self.model.predict(self.batch)[:4],
                                   self.model.predict(changed)[:4])

    def test_chart_context(self):
        chart = self.batch[["pickup", "delivery", "date", "weight", "distance", "equipment"]]
        enriched = chart_features(chart, self.train)
        means = market_context(self.batch)
        explicit = self.batch.assign(market_index=self.batch.date.map(means))
        np.testing.assert_allclose(self.model.predict(enriched, means),
                                   self.model.predict(explicit, means))
        with self.assertRaises(ValueError):
            market_context(enriched)

    def test_order_and_id_checks(self):
        template = pd.DataFrame({"load_id": self.batch.load_id[::-1], "predicted_rate": np.nan})
        values = np.arange(1, 9)
        result = fill_template(template, self.batch, values)
        np.testing.assert_array_equal(result.predicted_rate, values[::-1])
        with self.assertRaises(ValueError):
            fill_template(template.iloc[1:], self.batch, values)
        with self.assertRaises(ValueError):
            check_loads(self.batch.assign(load_id="duplicate"))


if __name__ == "__main__":
    unittest.main()
