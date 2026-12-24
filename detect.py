"""Detect unusual trading days. Run: python detect.py [prices.csv]"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = ["return", "ma_gap", "volatility", "volume_deviation"]


def load(path=None) -> pd.DataFrame:
    """A CSV with Date, Close, Volume columns, or the GOOG sample shipped with `backtesting`."""
    if path:
        df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    else:
        from backtesting.test import GOOG
        df = GOOG.copy()
    return df.sort_index()


def features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["return"] = out.Close.pct_change()
    out["ma_20"] = out.Close.rolling(20).mean()
    out["ma_gap"] = out.Close / out.ma_20 - 1
    out["volatility"] = out["return"].rolling(20).std()
    out["volume_deviation"] = out.Volume / out.Volume.shift(1).rolling(20).mean() - 1
    return out.dropna(subset=FEATURES)


def detect(f: pd.DataFrame, contamination: float = 0.02) -> pd.DataFrame:
    out = f.copy()
    # z-score of today's return against the previous 60 days only (no look-ahead)
    past = out["return"].shift(1).rolling(60)
    out["z"] = (out["return"] - past.mean()) / past.std()
    out["z_flag"] = out.z.abs() > 3
    # Isolation Forest is fitted on the whole history: retrospective analysis, not live detection
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    out["iso_flag"] = model.fit_predict(out[FEATURES]) == -1
    out["both"] = out.z_flag & out.iso_flag
    return out


def injection_test(df: pd.DataFrame, n: int = 20, seed: int = 7) -> dict:
    """Plant one-day price and volume shocks and measure how many each method flags."""
    rng = np.random.default_rng(seed)
    shocked = df.copy()
    shocked["Volume"] = shocked.Volume.astype(float)
    positions = rng.choice(np.arange(100, len(df) - 1, 30), n, replace=False)
    close, volume = shocked.columns.get_loc("Close"), shocked.columns.get_loc("Volume")
    for i in positions:
        shocked.iloc[i, close] *= 1 + rng.choice([-1, 1]) * 0.12
        shocked.iloc[i, volume] *= 4
    result = detect(features(shocked))
    hit = result.loc[shocked.index[positions]]
    return {"planted": n, "z_score": int(hit.z_flag.sum()), "isolation_forest": int(hit.iso_flag.sum())}


def plot(r: pd.DataFrame):
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    a.plot(r.index, r.Close, linewidth=1, label="Close")
    a.scatter(r.index[r.iso_flag], r.Close[r.iso_flag], color="red", s=18, label="Isolation Forest")
    a.scatter(r.index[r.z_flag], r.Close[r.z_flag], facecolors="none", edgecolors="black", s=70, label="Z-score")
    a.set_ylabel("Price")
    a.legend()
    b.plot(r.index, r.Volume / 1e6, linewidth=1)
    b.set_ylabel("Volume (million)")
    fig.tight_layout()
    fig.savefig("outputs/anomalies.png", dpi=120)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else None
    df = load(path)
    r = detect(features(df))
    plot(r)
    flagged = r[r.z_flag | r.iso_flag]
    flagged[["Close", "Volume", "return", "volume_deviation", "z", "z_flag", "iso_flag"]].round(4).to_csv(
        "outputs/flagged_days.csv")
    print(f"days analysed: {len(r)} ({r.index[0].date()} to {r.index[-1].date()})")
    print(f"z-score: {r.z_flag.sum()}  isolation forest: {r.iso_flag.sum()}  both: {r.both.sum()}")
    print(r[r.both].reindex(r[r.both]["return"].abs().sort_values(ascending=False).index)[
        ["Close", "return", "volume_deviation", "z"]].head(8).round(3).to_string())
    print("injection test:", injection_test(df))


if __name__ == "__main__":
    main()
