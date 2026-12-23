"""predict.py의 백테스트 결과를 단순 예측과 비교한다."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from model import log_vol, qlike

RESULTS = Path(__file__).resolve().parent.parent / 'results'


def range_loss(actual, low, high):
    """10%, 90% 분위수의 pinball 손실 합(%). 범위의 폭과 적중을 함께 본다."""
    return 100 * sum(np.maximum(q * (actual - b), (q - 1) * (actual - b)).mean()
                     for b, q in ((low, 0.1), (high, 0.9)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=RESULTS)
    args = parser.parse_args()
    d = pd.read_csv(args.out / 'backtest.csv', index_col=0, parse_dates=True).dropna()

    volatility = pd.DataFrame({
        name: {
            'QLIKE 손실': qlike(d['actual_var'], d[col]).mean(),
            '로그 RMSE': np.sqrt(((log_vol(d['actual_var']) - log_vol(d[col])) ** 2).mean()),
            '상관계수': np.corrcoef(log_vol(d['actual_var']), log_vol(d[col]))[0, 1],
        } for name, col in (('모델', 'model_var'), ('최근 22일 변동성', 'recent_var'))}).T
    ranges = pd.DataFrame({
        name: {
            '범위 손실': range_loss(d['actual_change'], d[low], d[high]),
            '적중률 (%)': d['actual_change'].between(d[low], d[high]).mean() * 100,
            '평균 폭 (%p)': (d[high] - d[low]).mean() * 100,
        } for name, low, high in (('모델', 'low', 'high'), ('고정 폭', 'fixed_low', 'fixed_high'))}).T
    loss = qlike(d['actual_var'], d['model_var']) - qlike(d['actual_var'], d['recent_var'])
    yearly = loss.groupby(d.index.year).mean()

    text = '\n'.join([
        f'테스트 구간: {d.index[0].date()} ~ {d.index[-1].date()} ({len(d)}거래일)', '',
        '[7거래일 변동성] 손실과 RMSE는 낮을수록 좋음', volatility.round(3).to_string(), '',
        '[80% 등락 범위] 적중률 목표는 80%', ranges.round(3).to_string(), '',
        '[연도별 QLIKE 차이] 음수면 모델이 최근 22일 변동성보다 나음', yearly.round(3).to_string(header=False)])
    print(text)
    (args.out / 'report.txt').write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
