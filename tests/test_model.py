import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'etc'))
from daily import run
from model import HORIZON, forecast


def fake_market(n=900):
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.003, n))
    return pd.DataFrame({
        'open': open_, 'close': close,
        'high': np.maximum(open_, close) * 1.004, 'low': np.minimum(open_, close) * 0.996,
        'vix': rng.uniform(12, 30, n), 'vxn': rng.uniform(15, 35, n),
    }, index=pd.bdate_range('2020-01-01', periods=n))


def test_future_data_does_not_change_forecast():
    market = fake_market()
    changed = market.copy()
    changed.iloc[701:] *= 3
    pd.testing.assert_frame_equal(forecast(market, 700, 701), forecast(changed, 700, 701))
    pd.testing.assert_frame_equal(forecast(market, 700, 701), forecast(market.iloc[:701], 700, 701))


def test_same_day_is_logged_once_and_old_rows_never_change(tmp_path):
    market = fake_market()
    run(market.iloc[:800], tmp_path)
    before = (tmp_path / 'log.csv').read_text()
    run(market.iloc[:800], tmp_path)
    assert (tmp_path / 'log.csv').read_text() == before
    run(market.iloc[:801], tmp_path)
    after = (tmp_path / 'log.csv').read_text()
    assert after.startswith(before) and len(after.splitlines()) == 3


def test_scored_only_after_horizon_with_correct_change(tmp_path):
    market = fake_market()
    run(market.iloc[:800], tmp_path)
    run(market.iloc[:800 + HORIZON - 1], tmp_path)
    assert len(pd.read_csv(tmp_path / 'scores.csv')) == 0
    run(market.iloc[:800 + HORIZON], tmp_path)
    scores = pd.read_csv(tmp_path / 'scores.csv')
    assert len(scores) == 1
    expected = np.log(market['close'].iloc[799 + HORIZON] / market['close'].iloc[799])
    assert np.isclose(scores['actual_change'][0], expected)
