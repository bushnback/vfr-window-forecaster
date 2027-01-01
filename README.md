# VFR Window Forecaster

Gives the chance of a flyable window for visual flight (VFR), 1 to 10 days ahead: at least two hours in a row between 08:00 and 17:00 local time with visibility of 5 km or more and cloud no lower than 1,500 ft. It covers Helsinki (EFHK), Turku (EFTU) and Tampere (EFTP).

It is a prototype, built with Claude Code to answer one question: **does machine learning beat the fixed rules in [VFR Forecast Follower](https://github.com/bushnback/vfr-forecast-follower)?** The short story is in [VFR forecasting: what works better, rule-based decisions or machine learning?](https://portfolio.bushnback.com/blog/rules-or-machine-learning/)

Not for flight planning. Always check the official aviation weather.

## Result

Wrong decisions per 100 days in the dark months (January to March, October to December) of 2026, which the system had never seen. A missed window and a wasted booking count the same. 171 days at each of three airports.

| Days ahead | Machine learning | Rules | Booking every day | Windows found: ML | Windows found: rules |
|---|---|---|---|---|---|
| 1 | **21** | 22 | 37 | 85% | 75% |
| 2 | **22** | 25 | 37 | 85% | 73% |
| 3 | **24** | 26 | 37 | 85% | 71% |
| 4 | **25** | 31 | 37 | 87% | 69% |
| 5 | **27** | 34 | 37 | 87% | 67% |
| 6 | **28** | 35 | 37 | 88% | 66% |
| 7 | **28** | 32 | 37 | 92% | 73% |
| 8 | **31** | 33 | 37 | 95% | 73% |
| 9 | **32** | 35 | 37 | 97% | 69% |
| 10 | **36** | 44 | 37 | 97% | 63% |

ML says go at 50% or more; the rules say go at "likely" or "close call". More in `results/final.txt`.

## Models

- **Gradient boosted trees** (scikit-learn `HistGradientBoostingClassifier`), one for each hour and one for the whole day
- **Extremely randomised trees** (`ExtraTreesClassifier`), a relative of random forest
- **Logistic regression** with every input, and each input combined with the number of days ahead
- **Joined by** a small logistic regression, trained on predictions for weeks the models had not seen

On their own in 2024–25, dark months, without the ensembles: logistic regression 0.1587, extremely randomised trees 0.1602, boosted trees 0.1623, all joined 0.1578 (Brier score, lower is better). So with these inputs and this much data the problem is close to linear. Some of the non-linear work is already done in the inputs, such as "the clearest two hours in a row".

## Inputs

- ECMWF forecasts as issued: cloud, temperature, dew point, wind, rain, pressure, mixing height, visibility, and how the last four runs changed
- GFS, ICON and GEM, up to seven days ahead
- The ECMWF (51 members) and NOAA (31 members) ensembles: how many members give a dry, high cloud base, and how much they differ. If they are late one evening, a second model without them makes the forecast
- The latest airport reports (METARs), the time of year, and what is usual for the season

## What mattered: SHAP

Share of the total effect for the whole system, dark months of 2026 (`explain.py`):

| Input | Share |
|---|---|
| ECMWF and NOAA ensembles | 29.4% |
| Low cloud | 20.7% |
| GFS, ICON and GEM | 9.9% |
| Dew point and dryness | 9.4% |
| Time of year | 7.3% |
| Wind | 4.7% |
| Temperature | 4.3% |
| Pressure | 4.0% |
| Mixing height | 3.1% |
| Latest METARs | 2.2% |
| Which airport | 2.0% |
| Visibility | 1.7% |
| Middle cloud | 0.9% |
| Rain | 0.4% |

The strongest single input in the boosted trees is the share of ECMWF's 51 members with an estimated cloud base above 1,000 ft. Before the ensembles were added, low cloud led with 24%, then dew point and dryness with 17% (`results/shap_without_ensembles.json`).

## Experiments

Judged on 2024–25 only, each day by models that never saw its 24-day block. Error is the Brier score in the dark months, averaged over 1 to 10 days ahead; lower is better. Always giving the seasonal average scores 0.213, and the rules 0.188 after turning their calls into fair percentages.

| Experiment | Error | Did it help? |
|---|---|---|
| ECMWF only | 0.1616 | starting point |
| Add GFS, ICON and GEM | **0.1578** | **Yes**, 2–7% up to a week ahead |
| Half of the training weeks → all of them | 0.125 → 0.116 (1–3 days), 0.162 → 0.155 (4–7), 0.212 → 0.202 (8–10) | **Yes**, and it hasn't levelled off |
| Remove every date | 0.1583 | No difference up to 6 days, slightly worse beyond |
| Add 6,020 airport-days of observed weather from 2018 on | 0.1585 | No |
| Add the 60 most similar past days (k-nearest neighbours) | 0.1585 | No |
| Add seven nearby airports | 0.1590 | No |
| Weight the winter more, or change the tree settings | within 0.0004 | No |
| Add the ECMWF and NOAA ensembles (51 and 31 members) | 0.1573 → **0.1535** * | **Yes**, mostly at 8–10 days |
| Also learn from 3½ more winters of ensemble forecasts, since October 2020 | 0.1549 * | No |

\* Trained on dark months only, so compared with its own starting point.

The ensembles were the one improvement chosen after the benchmark. They were then checked on 2026, so this is a second look at that year. In the version that now runs daily, the error at 8–10 days fell from 0.219 to 0.209 (4.5%). At 1–7 days it changed by less than 0.5%. Wrong decisions per 100 days, 1 to 10 days ahead: 21, 22, 23, 25, 27, 29, 28, 31, 31, 35 (`python final.py ensembles`, `results/final_ensembles.txt`). The table at the top is still the first, untouched benchmark, without them.

The extra winters probably didn't help because the ensemble archive has no low cloud, and ECMWF's total cloud is missing from April 2024 to November 2025.

## Run it

Python 3.11 or newer.

```
pip install -r requirements.txt

python runs.py && python multi.py && python metars.py   # download: about 30 minutes, paced for the free services
python ens.py && python gefs.py                         # ensembles: about 25 minutes
python check_truth.py      # airport reports to flyable hours
python build.py            # training data, and the rule-based app replayed on the same forecasts
python tune.py             # comparisons on 2024-25
python final.py            # the benchmark on 2026
python wrong.py            # the table above
python live.py --train     # train on everything and forecast the next ten days
python daily.py            # every evening: forecast, score finished days, write results.html
```

`runs.py`, `multi.py` and `metars.py` stop at the end of 2026; change the dates in them to go further. The season's average uses every year of reports before 2024, so small differences from the numbers above are normal.

Experiments: `variants.py` (dates, older weather; needs `old.py` and `pattern.py`), `curve.py` (amount of history), `long.py` and `confirm.py` (more winters of ensembles), `explain.py` (needs `pip install shap`), `which.py` (cold, dry air from the north).

## Checks

- `check_app.py`: the replay of the rule-based app gives the app's own call in 407 of 409 stored cases.
- `check_leak.py`: scrambles everything that came after a forecast was made and confirms that the inputs don't change. It caught a real mistake: early versions could see 12 hours too far.
- `check_ensemble.py`: the ensembles match the right day, in winter and summer, and no forecast opens one from after its own evening.
- `check_truth.py`: the flyable hours agree with the app on all 756 hours compared.
- `check_score.py`: counts the running score a second time by other means.

## Known limits

- Less than two years of training data, and the three airports often share the same weather.
- The rules were replayed on ECMWF forecasts only. The live app also uses airport forecasts (TAFs) for the last day, so it may do better there.
- From about 8 days ahead it is no better than the rules combined with the time of year. In December 2026 alone it was worse than the rules at 8–10 days: 49 wrong in 100 against 34.
- Four days or more ahead it is a little too sure: where it said about 70%, 65% came true.

## Sources

- Forecasts: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0), with data from ECMWF, NOAA, DWD and Environment Canada
- Ensembles: ECMWF IFS ENS and NOAA GEFS, processed by [dynamical.org](https://dynamical.org/) (CC BY 4.0)
- Airport reports: [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/) and [aviationweather.gov](https://aviationweather.gov/)
- `app/` is a copy of the rules from VFR Forecast Follower, commit `0323419`
