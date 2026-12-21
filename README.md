# Freight rate prediction

Estimate the total posted price in dollars for each November and December 2025 load. The model fits a regularized regression to log dollars per mile and estimates a small correction for each direction of travel. It can price a route with no history using the load, coordinates and market context.

## Reproduce

Tested on Python 3.12, CPU only. Put the four original CSVs in a local `data/` directory. Either the supplied hyphenated names or the underscore versions work.

```text
data/
  train-test.csv
  validation.csv
  validation-predictions-template.csv
  december-chart-inputs.csv
```

Run from this directory in a fresh environment. On Windows, activate the environment with `.venv\Scripts\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python run.py --evaluate
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv --output-dir outputs/scorer_results
```

The tests use synthetic fixtures. Omit `--evaluate` for just the final fit and predictions. Use `--data PATH` to read a different input folder. The output is separate so the original templates stay empty. No external data, network calls during training, GPU or saved weights are needed.

| Output under `outputs/` | Contents |
| --- | --- |
| `validation_predictions.csv` | 12,000 IDs in template order, dollar predictions to cents |
| `december_chart_inputs.csv` | All 31 original scenarios with the last column filled |
| `scorer_results/candidate_december.png` | Chart drawn by the supplied, unchanged scorer |
| `metrics.csv` | Fold, pooled and city stress metrics when evaluating |
| `audit.csv`, `drift.csv` | Data quality, new locations and monthly quote correlations |

The scorer checks file structure, IDs, values and chart conditions. Only Spotter has the final labels. The repository excludes the assessment data and generated CSVs.

## Evidence from development data

Each split trains on all months from January through the cutoff. It then predicts two months in one batch without updating from either month's labels. The baseline multiplies distance by the historical median rate per mile for that equipment and mileage decile. The model and baseline see the same historical loads. MAE is mean absolute dollar error per load. MedAE is median absolute dollar error. Pooled metrics use all 28,890 out-of-fold predictions.

| Fit through | Predict | Loads | Baseline MAE | Model MAE | Model MedAE |
| --- | --- | ---: | ---: | ---: | ---: |
| April | May–June | 9,696 | $201.30 | $84.59 | $20.49 |
| June | July–August | 9,671 | $134.74 | $80.47 | $18.86 |
| August | September–October | 9,523 | $134.94 | $84.31 | $19.18 |
| Pooled | May–October | 28,890 | $157.15 | $83.12 | $19.46 |

These are model selection backtests. Removing the annual sine and cosine increased pooled MAE to $87.64. Removing the route correction increased it to $87.30. The largest 1% of errors contributed 61.5% of absolute dollar loss, so the median alone understates the risk. Pooled RMSE was $624.84 versus $644.91 for the baseline.

Eight cities are new in the final inputs. A separate stress test draws four historical cities with seed 42, removes all their trips from January–August and scores only September–October trips touching them. Median absolute percentage error was 1.20% on 1,470 trips versus 1.03% across the ordinary September–October fold. The stress sample has a different mix of trips, so this comparison does not isolate the effect of a new city.

## Implementation and assumptions

- `run.py` checks keys, dates and prices, restores chart coordinates from the training city lookup, and maps each result back by ID. The two templates stay independent.
- `model.py` learns weight medians by equipment and spline knots from each training partition. Negative weights are treated as sign errors since their magnitudes fall in the observed positive range. A missing weight uses its equipment median.
- A pilot ridge fit flags training prices outside a factor of 1.5 of the fitted value. This broad log-scale cutoff limits the influence of gross anomalies. On the full fit it flags 677 of 48,000 rows. No price-based filtering occurs on evaluation rows.
- Cubic splines model log mileage and weight. Bounded polynomial terms model pickup, delivery and midpoint geography. Time features include a linear trend, weekly and annual sine/cosine pairs, and progress through the final month of each quarter interacted with equipment. Annual behavior is uncertain with only ten months of training.
- The model uses the mean available market index on the same date and the load's deviation from that mean. Missing indices and the fixed chart use zero deviation. The forecast assumes a batch of same-day input features is available. Each holdout builds its daily means from its own input columns without prices. A live quoting system would need an as-of index and fresh backtesting. A date without any observed index raises an error.
- The second ridge fit estimates the typical log rate. For each ordered pickup and delivery pair, add the sum of training log residuals divided by the number of observations plus two. This shrinks sparse routes toward the global prediction. Unseen routes have zero correction. Exponentiation and multiplication by distance yield a positive dollar prediction.
- `evaluate.py` runs the time splits, feature comparisons, and city stress test. It uses the unlabeled file only to summarize feature coverage and drift. The quote field changes behavior across months and is excluded from every fit. IDs are used only as keys.
