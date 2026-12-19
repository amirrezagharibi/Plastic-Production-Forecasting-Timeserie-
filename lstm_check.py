"""Optional check: how stable is an LSTM on this series?

Trains a two-layer LSTM (last 3 years -> next year) on 1950-2010 and forecasts
2011-2019 recursively, for three ways of preparing the series and five random seeds.

Requires TensorFlow:  pip install tensorflow
Run from the repository root:  python lstm_check.py   (about 3 minutes on a CPU)
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import tensorflow as tf

N_LAGS, EPOCHS, SEEDS = 3, 300, range(5)

production = pd.read_csv("data/global_plastics_production.csv", index_col="year")["production_tonnes"]
train = production.loc[:2010].to_numpy(dtype=float)
test = production.loc[2011:].to_numpy(dtype=float)


def mape(actual, forecast):
    return np.mean(np.abs((actual - forecast) / actual)) * 100


# Each preparation maps the training series to model space and maps forecasts back.
PREPARATIONS = {
    "Raw levels (tonnes)": (lambda x: x, lambda f, x: f),
    "Scaled levels (÷ training max)": (lambda x: x / x.max(), lambda f, x: f * x.max()),
    "Scaled yearly changes": (
        lambda x: np.diff(x) / np.abs(np.diff(x)).max(),
        lambda f, x: x[-1] + np.cumsum(f * np.abs(np.diff(x)).max()),
    ),
}


def lstm_forecast(series, horizon, seed):
    tf.keras.utils.set_random_seed(seed)
    X = np.array([series[i:i + N_LAGS] for i in range(len(series) - N_LAGS)])[..., None]
    y = series[N_LAGS:]
    model = tf.keras.Sequential([
        tf.keras.Input((N_LAGS, 1)),
        tf.keras.layers.LSTM(50, activation="relu", return_sequences=True),
        tf.keras.layers.LSTM(50, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=EPOCHS, verbose=0)

    history, out = list(series[-N_LAGS:]), []
    for _ in range(horizon):
        step = float(model(np.array(history[-N_LAGS:])[None, :, None], training=False)[0, 0])
        history.append(step)
        out.append(step)
    return np.array(out)


rows = []
for name, (prepare, restore) in PREPARATIONS.items():
    errors = [mape(test, restore(lstm_forecast(prepare(train), len(test), s), train)) for s in SEEDS]
    rows.append({"Preparation": name, "Mean MAPE (%)": np.mean(errors),
                 "Min": np.min(errors), "Max": np.max(errors)})

print(pd.DataFrame(rows).round(1).to_string(index=False))
