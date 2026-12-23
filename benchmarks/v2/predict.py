"""7거래일 뒤 가격 예측.

가격을 직접 예측하지 않고 7거래일 뒤까지의 로그 수익률을 예측한 뒤 가격으로 환산한다.
가격은 계속 새로운 최고가로 올라가 학습 때 본 범위를 벗어나지만, 수익률의 범위는 안정적이다.
방향은 맞히기 어렵지만 변동폭은 어느 정도 예측되므로, 80% 확률로 들어올 가격 범위도 함께 예측한다.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # 창을 띄우지 않고 PNG 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
FORECAST_HORIZON = 7  # 7거래일 후를 예측
TRAIN_RATIO = 0.8
REFIT_EVERY = 250  # 테스트 구간에서 약 1년마다 그때까지의 데이터로 다시 학습
RANGE_QUANTILES = (0.1, 0.9)  # 80% 예측 범위
target_columns = ['QQQ ETF']


def make_features(data, target):
    """각 날짜에서 그날까지의 정보만으로 만든 입력값"""
    price = np.log(data[target])
    daily = price.diff()
    vix = np.log(data['VIX 지수'])
    f = {f'수익률_{k}일': price.diff(k) for k in (1, 5, 10, 20, 60, 120)}
    f['변동성_20일'] = daily.rolling(20).std()
    f['변동성_60일'] = daily.rolling(60).std()
    f['변동성_비율'] = f['변동성_20일'] / f['변동성_60일']
    f['이격도_50일'] = price - price.rolling(50).mean()
    f['이격도_200일'] = price - price.rolling(200).mean()
    f['고점대비_하락'] = price - price.rolling(250, min_periods=60).max()
    f['VIX'] = vix
    f['VIX_5일변화'] = vix.diff(5)
    f['VIX_60일평균대비'] = vix - vix.rolling(60).mean()
    for col in ['금 가격', '달러 인덱스', '러셀 2000 ETF', '다우 존스 ETF', 'S&P 500 ETF']:
        for k in (5, 20):
            f[f'{col}_{k}일'] = np.log(data[col]).diff(k)
    for col in ['2년 만기 미국 국채 수익률', '10년 만기 미국 국채 수익률', '기준금리', '실업률',
                '10년 기대 인플레이션율', '30년 고정금리 모기지']:
        f[f'{col}_20일변화'] = data[col].diff(20)
    f['장단기 금리차'] = data['장단기 금리차']
    f['금융스트레스지수'] = data['금융스트레스지수']
    f['소비자심리_60일변화'] = data['미시간대 소비자 심리지수'].diff(60)
    f['물가상승률_1년'] = np.log(data['소비자 물가지수']).diff(250)
    return pd.DataFrame(f)


def log_volatility(daily, days):
    return np.log(np.sqrt((daily ** 2).rolling(days).mean()) + 1e-4)


def make_volatility_features(data, target):
    daily = np.log(data[target]).diff()
    vix = np.log(data['VIX 지수'])
    f = {f'변동성_{k}일': log_volatility(daily, k) for k in (5, 10, 22, 66)}
    f['변동성_1일'] = np.log(daily.abs() + 1e-3)
    f['VIX'] = vix
    f['VIX_5일변화'] = vix.diff(5)
    f['하락폭_5일'] = daily.clip(upper=0).rolling(5).sum()
    return pd.DataFrame(f)


def build_trees():
    # benchmarks/compare_v2.py의 검증 구간 비교에서 고른 설정
    return ExtraTreesRegressor(n_estimators=200, max_depth=5, min_samples_leaf=50,
                               max_features=0.4, random_state=0, n_jobs=2)


def predict_block(X, V, y, future_vol, train, test):
    """train 행으로 학습해 test 행의 수익률과 80% 범위(로그 수익률)를 예측한다."""
    average = y[train].mean()
    # 변동이 심했던 시기의 비중을 낮춰 학습하고, 과신을 줄이려고 과거 평균과 반씩 섞는다.
    weight = np.exp(-2 * V.loc[train, '변동성_22일'])
    trees = build_trees().fit(X[train], y[train], sample_weight=weight)
    expected = (trees.predict(X[test]) + average) / 2

    models = [make_pipeline(StandardScaler(), Ridge(1)), build_trees()]
    for model in models:
        model.fit(V[train], future_vol[train])
    scale_train, scale_test = (np.exp(np.mean([m.predict(V[rows]) for m in models], axis=0))
                               for rows in (train, test))
    low, high = np.quantile((y[train] - average) / scale_train, RANGE_QUANTILES)
    fixed_low, fixed_high = np.quantile(y[train], RANGE_QUANTILES)
    return pd.DataFrame({
        'Predicted': expected,
        'Low': average + low * scale_test,
        'High': average + high * scale_test,
        # 비교 기준: 언제나 과거 평균만큼 오르고, 범위도 늘 같다고 보는 예측
        'AverageRise': average,
        'FixedLow': fixed_low,
        'FixedHigh': fixed_high,
    }, index=X.index[test])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=BASE_DIR / 'total.csv')
    parser.add_argument('--out', type=Path, default=BASE_DIR, help='결과를 저장할 폴더')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data, parse_dates=['날짜']).sort_values('날짜').reset_index(drop=True)
    n = len(data)
    rows = np.arange(n)
    split = int(n * TRAIN_RATIO)
    # 정답이 아직 없는 마지막 7일은 최신 데이터까지 학습한 모델로 따로 예측한다.
    starts = [*range(split, n - FORECAST_HORIZON, REFIT_EVERY), n - FORECAST_HORIZON]

    result = {}
    for col in target_columns:
        price = data[col]
        daily = np.log(price).diff()
        X, V = make_features(data, col), make_volatility_features(data, col)
        y = np.log(price.shift(-FORECAST_HORIZON) / price)
        future_vol = log_volatility(daily, FORECAST_HORIZON).shift(-FORECAST_HORIZON)
        usable = (X.notna().all(axis=1) & V.notna().all(axis=1)).to_numpy()

        blocks = []
        for start, end in zip(starts, starts[1:] + [n]):
            # 예측 시작일 전에 정답이 확정된 행만 학습에 사용한다.
            train = usable & (rows + FORECAST_HORIZON < start)
            test = (rows >= start) & (rows < end)
            blocks.append(predict_block(X, V, y, future_vol, train, test))
        predicted = np.exp(pd.concat(blocks)).mul(price.iloc[split:], axis=0)
        predicted.insert(0, 'Actual', price.iloc[split:])
        result.update({f'{col}_{name}': predicted[name] for name in predicted})

    # 날짜 = 기준일, Actual = 기준일의 실제가, 나머지 = 기준일의 7거래일 뒤 예측가
    # 테스트 구간(학습에 쓰지 않은 기간)만 저장한다.
    test = pd.DataFrame(result)
    test.insert(0, '날짜', data['날짜'].iloc[split:].dt.strftime('%Y-%m-%d'))
    output_path = args.out / 'predicted_stock.csv'
    test.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f'Predictions saved to {output_path}')

    # 같은 날짜끼리 비교하도록 예측을 목표일(7거래일 뒤)에 맞춰 그린다.
    dates = pd.to_datetime(test['날짜'])
    for col in target_columns:
        plt.figure(figsize=(12, 6))
        plt.plot(dates, test[f'{col}_Actual'], label='Actual', alpha=0.7)
        plt.plot(dates, test[f'{col}_Predicted'].shift(FORECAST_HORIZON),
                 label='Predicted 7 trading days earlier', alpha=0.7)
        plt.fill_between(dates, test[f'{col}_Low'].shift(FORECAST_HORIZON),
                         test[f'{col}_High'].shift(FORECAST_HORIZON),
                         color='tab:orange', alpha=0.2, label='80% range')
        plt.title(f'{col} - test period')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.savefig(args.out / f'prediction_{col}.png', dpi=120)
        plt.close()


if __name__ == '__main__':
    main()
