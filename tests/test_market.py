import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'etc'))
import market

GOOD = pd.DataFrame({'Close': [1.0]}, index=pd.to_datetime(['2026-12-29']))


def test_download_retries_until_data_arrives(monkeypatch):
    replies = [pd.DataFrame(), GOOD]
    monkeypatch.setattr(market.yf, 'download', lambda *a, **k: replies.pop(0))
    assert market.download('^VXN', wait=0) is GOOD
    assert not replies


def test_download_stops_when_a_ticker_never_arrives(monkeypatch):
    monkeypatch.setattr(market.yf, 'download', lambda *a, **k: pd.DataFrame())
    with pytest.raises(RuntimeError, match='VXN'):
        market.download('^VXN', wait=0)
