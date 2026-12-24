import pandas as pd

from detect import detect, features, injection_test, load


def test_z_score_has_no_lookahead():
    df = load()
    full, part = detect(features(df)), detect(features(df.iloc[:1000]))
    pd.testing.assert_series_equal(full.z.loc[part.index], part.z)


def test_planted_shocks_are_mostly_found():
    result = injection_test(load())
    assert result["isolation_forest"] >= 15
