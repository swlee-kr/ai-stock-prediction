"""7거래일 뒤 가격 예측.

가격을 직접 예측하지 않고 7거래일 뒤까지의 로그 수익률을 예측한 뒤 가격으로 환산한다.
가격은 계속 새로운 최고가로 올라가 학습 때 본 범위를 벗어나지만, 수익률의 범위는 안정적이다.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # 창을 띄우지 않고 PNG 파일로 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

BASE_DIR = Path(__file__).resolve().parent
FORECAST_HORIZON = 7  # 7거래일 후를 예측
TRAIN_RATIO = 0.8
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


def build_model():
    # benchmarks/compare_models.py의 검증 구간 비교에서 고른 설정
    return ExtraTreesRegressor(n_estimators=300, max_depth=5, min_samples_leaf=50,
                               max_features=0.4, random_state=0, n_jobs=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=BASE_DIR / 'total.csv')
    parser.add_argument('--out', type=Path, default=BASE_DIR, help='결과를 저장할 폴더')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(args.data, parse_dates=['날짜']).sort_values('날짜').reset_index(drop=True)
    split = int(len(data) * TRAIN_RATIO)
    rows = np.arange(len(data))

    result, first_row = {}, 0
    for col in target_columns:
        X = make_features(data, col)
        price = data[col]
        y = np.log(price.shift(-FORECAST_HORIZON) / price)
        usable = X.notna().all(axis=1)
        first_row = max(first_row, int(usable.idxmax()))

        # 정답 날짜까지 학습 구간 안에 있는 행만 학습에 사용한다.
        train = usable & (rows + FORECAST_HORIZON < split)
        predicted = pd.Series(np.nan, index=data.index)
        predicted[usable] = build_model().fit(X[train], y[train]).predict(X[usable])

        # 아직 정답이 없는 최근 7일은 성능 평가에 쓰이지 않으므로, 최신 데이터까지 다시 학습해 예측한다.
        known, future = usable & y.notna(), usable & y.isna()
        predicted[future] = build_model().fit(X[known], y[known]).predict(X[future])

        result[f'{col}_Predicted'] = price * np.exp(predicted)
        result[f'{col}_Actual'] = price
        # 비교 기준: 언제나 학습 구간의 평균만큼 오른다고 보는 예측
        result[f'{col}_AverageRise'] = price * np.exp(y[train].mean())

    # 날짜 = 기준일, Predicted = 기준일의 7거래일 뒤 예측가, Actual = 기준일의 실제가
    result_data = pd.DataFrame(result)
    result_data.insert(0, '날짜', data['날짜'].dt.strftime('%Y-%m-%d'))
    # 기준일이 테스트 구간에 있는 행만 성능 평가에 사용한다.
    result_data.insert(1, '구간', np.where(rows >= split, 'test', 'train'))
    result_data = result_data.iloc[first_row:]
    output_path = args.out / 'predicted_stock.csv'
    result_data.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f'Predictions saved to {output_path}')

    # 같은 날짜끼리 비교하도록 예측을 목표일(7거래일 뒤)에 맞춰 그린다.
    test = result_data[result_data['구간'] == 'test']
    dates = pd.to_datetime(test['날짜'])
    for col in target_columns:
        plt.figure(figsize=(12, 6))
        plt.plot(dates, test[f'{col}_Actual'], label='Actual', alpha=0.7)
        plt.plot(dates, test[f'{col}_Predicted'].shift(FORECAST_HORIZON),
                 label='Predicted 7 trading days earlier', alpha=0.7)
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
