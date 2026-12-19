# Global plastic production forecasting to 2050

Global plastic production grew from 2 million tonnes (Mt) in 1950 to about 460 Mt in
2019. This project compares five time-series forecasting methods on years they have not
seen, then uses them to project production to 2050.

![Projections to 2050](figures/forecasts_2050.png)

## Data

Annual global plastic production, 1950–2019 (70 values), in `data/`. The 2016–2018
values rise by exactly 5 % a year, so they are estimates between the 2015 and 2019 data.

## Models

| Model | Idea |
|---|---|
| Drift (baseline) | Last value plus the average yearly change over the last 10 years |
| Linear trend | Straight line in time |
| Quadratic trend | Second-degree polynomial in time |
| Quartic trend | Fourth-degree polynomial in time |
| ARIMA(1,2,1) | Models the second difference of the series. The ADF test chose two differences; ACF and PACF guided the AR and MA orders. |

## Method

1. **Hold-out test.** Train on 1950–2010 and forecast 2011–2019.
2. **Rolling-origin backtest.** Repeat the test from each start year from 2001 to 2010:
   train on the data up to that year and forecast to 2019. Average the error over the
   ten start years.
3. **Projection.** Refit every model on 1950–2019 and forecast to 2050.

Error is measured as mean absolute percentage error (MAPE).

## Results

| Model | Hold-out MAPE 2011–19 | Backtest mean MAPE (range) | 2030 (Mt) | 2050 (Mt) |
|---|---|---|---|---|
| ARIMA(1,2,1) | 4.0 % | **4.4 %** (2.9–8.5) | 639 | 1,041 |
| Quadratic trend | 4.7 % | 5.5 % (3.5–8.4) | 602 | 974 |
| Drift (baseline) | 5.8 % | 5.7 % (3.8–11.1) | 649 | 992 |
| Quartic trend | **1.6 %** | 14.6 % (1.6–24.9) | 672 | 1,274 |
| Linear trend | 28.4 % | 31.1 % (28.4–35.0) | 415 | 537 |

![Hold-out forecasts](figures/holdout_forecasts.png)

- **One test period can mislead.** The quartic trend wins the 2011–2019 test, but the
  backtest shows that was luck: from other start years its error reaches 25 %.
- **ARIMA(1,2,1) is the most reliable**, with the lowest average backtest error. Its worst
  case (8.5 %) is close to the quadratic trend's. The straight line fails because the
  series curves upward.
- **Long-range forecasts diverge.** Four models were within 6 % over 2011–2019, yet their
  2050 projections range from 974 to 1,274 Mt. The spread between models is the most
  honest summary of the uncertainty.

### What about an LSTM?

An LSTM (last 3 years → next year) was also tested. With only 58 training windows, its
error depends mostly on how the series is prepared and on the random seed:

| Preparation | Hold-out MAPE, 5 seeds |
|---|---|
| Raw levels | 1.9 % (0.8–4.3) |
| Scaled levels | 9.9 % (8.5–11.3) |
| Scaled yearly changes | 6.5 % (4.2–9.5) |

A model whose error swings this much is not reliable for a 30-year forecast, so it is
left out of the comparison. `lstm_check.py` reproduces these numbers.

## Limitations

- One value per year gives small test sets.
- The 2016–2018 values are estimates.
- No model uses drivers such as GDP, policy or recycling rates.

## Run

Tested with Python 3.13.

```bash
pip install -r requirements.txt
jupyter notebook plastic_production_forecasting.ipynb
```

The LSTM check also needs TensorFlow: `pip install tensorflow`, then `python lstm_check.py`.

## Files

| File | Contents |
|---|---|
| `plastic_production_forecasting.ipynb` | Models, hold-out test, backtest and 2050 projections |
| `lstm_check.py` | Optional LSTM stability check |
| `data/global_plastics_production.csv` | Annual production, 1950–2019 |
| `figures/` | Figures saved by the notebook |

## Data source

Our World in Data, "Global plastics production", based on Geyer, R., Jambeck, J. R., &
Law, K. L. (2017). Production, use, and fate of all plastics ever made. *Science
Advances*, 3(7), e1700782, and OECD (2022), *Global Plastics Outlook*.
https://ourworldindata.org/grapher/global-plastics-production
