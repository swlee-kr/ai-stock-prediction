"""QQQ의 앞으로 7거래일 변동성과 80% 등락 범위를 예측하는 모델.

HAR(Heterogeneous AutoRegressive) 구조의 선형 모델이다. 최근 1/5/10/22/66일 변동성과
나스닥 100 변동성 지수(VXN)로 앞으로의 변동성을 예측한다.
benchmarks/compare_volatility.py의 검증 구간 비교에서 골랐다.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON = 7
RANGE_QUANTILES = (0.1, 0.9)
MIN_VARIANCE = 1e-6


def log_vol(variance):
    return 0.5 * np.log(variance + 1e-8)


def make_features(market):
    """각 날짜에서 그날 장 마감까지의 정보만으로 만든 입력값"""
    o, h, l, c = (np.log(market[k]) for k in ('open', 'high', 'low', 'close'))
    # Garman-Klass 변동성 + 야간 변동. 종가만 쓸 때보다 하루의 움직임을 정확히 잰다.
    daily = ((o - c.shift()) ** 2 + 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2).clip(lower=1e-7)
    features = {f'range_vol_{k}': log_vol(daily.rolling(k).mean()) for k in (1, 5, 10, 22, 66)}
    features['vxn'] = np.log(market['vxn'])
    return pd.DataFrame(features)


def make_targets(market):
    """앞으로 7거래일의 하루 평균 분산과 로그 수익률"""
    close = np.log(market['close'])
    variance = (close.diff() ** 2).rolling(HORIZON).mean().shift(-HORIZON)
    return variance, close.shift(-HORIZON) - close


def forecast(market, start, end):
    """start 행 전에 정답이 확정된 데이터로 학습해 [start, end) 행을 예측한다."""
    X = make_features(market)
    variance, change = make_targets(market)
    recent = (np.log(market['close']).diff() ** 2).rolling(22).mean()  # 비교 기준: 최근 22일 변동성
    rows = np.arange(len(market))
    usable = (X.notna().all(axis=1) & recent.notna() & variance.notna()).to_numpy()
    train = usable & (rows + HORIZON < start)
    test = (rows >= start) & (rows < end)

    model = make_pipeline(StandardScaler(), Ridge(10)).fit(X[train], log_vol(variance[train]))
    raw = pd.Series(np.nan, index=X.index)
    raw[train | test] = np.exp(2 * model.predict(X[train | test]))

    def correct_bias(estimate):
        # 로그 변환 등으로 생기는 평균적인 치우침을 학습 구간에서 보정한다.
        return (estimate * (variance[train] / estimate[train]).mean()).clip(lower=MIN_VARIANCE)

    model_var, recent_var = correct_bias(raw), correct_bias(recent)
    spread = np.sqrt(model_var)
    average = change[train].mean()
    low, high = np.quantile((change[train] - average) / spread[train], RANGE_QUANTILES)
    fixed_low, fixed_high = np.quantile(change[train], RANGE_QUANTILES)
    return pd.DataFrame({
        'model_var': model_var[test],
        'recent_var': recent_var[test],
        'low': average + low * spread[test],
        'high': average + high * spread[test],
        # 비교 기준: 언제나 같은 폭의 범위
        'fixed_low': fixed_low,
        'fixed_high': fixed_high,
    })


def qlike(actual_var, predicted_var):
    """변동성 예측의 표준 손실. 0이면 완벽하고, 위험을 작게 볼수록 크게 벌한다."""
    ratio = np.maximum(actual_var, MIN_VARIANCE) / predicted_var
    return ratio - np.log(ratio) - 1


def annual_percent(variance):
    return np.sqrt(variance * 252) * 100
