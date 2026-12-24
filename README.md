# Stock Market Anomaly Detection
Flags unusual trading days using returns, moving averages, volatility and volume deviation.

## Run
    pip install -r requirements.txt
    python detect.py               # GOOG sample
    python detect.py prices.csv    # your CSV with Date, Close, Volume
    python -m pytest

## Data
Daily Google (GOOG) prices, August 2004 to March 2013: the sample shipped with the `backtesting`
Python package. It is loaded from the package, not copied here (only flagged days are saved).

## Methods
- **Z-score:** return more than 3 standard deviations from the previous 60 days
- **Isolation Forest:** 4 features, 200 trees, 2% contamination (a chosen setting, not a finding)

## Results
- 2,128 days analysed (17 Sep 2004 to 1 Mar 2013)
- Z-score flagged 27 days, Isolation Forest 43, both 15
- Largest move flagged by both: +20.0% on 18 Apr 2008
- Injection test (20 planted shocks of +/-12% price and 4x volume): z-score 19, Isolation Forest 16

![Flagged days](outputs/anomalies.png)

## Assumptions and limitations
- Isolation Forest is fitted on the whole history, so it is retrospective and not a live detector
- Planted shocks are large; subtler events would be harder to catch
- There are no true anomaly labels, so precision on real days is unknown
- "Irregular" means statistically unusual; it does not show manipulation or wrongdoing
- One stock only; this is not trading advice
