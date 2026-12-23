"""과거 구간에서 변동성 모델을 시험한다(백테스트). 결과는 report.py로 확인한다."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from market import fetch_market
from model import HORIZON, annual_percent, forecast, make_targets

RESULTS = Path(__file__).resolve().parent.parent / 'results'
TEST_START = '2022-10-07'
REFIT_EVERY = 250  # 약 1년마다 그때까지의 데이터로 다시 학습


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, help='저장된 시장 데이터 CSV (없으면 새로 받음)')
    parser.add_argument('--out', type=Path, default=RESULTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    market = pd.read_csv(args.data, index_col=0, parse_dates=True) if args.data else fetch_market()
    n = len(market)
    first = int(market.index.searchsorted(pd.Timestamp(TEST_START)))
    blocks = [forecast(market, start, min(start + REFIT_EVERY, n)) for start in range(first, n, REFIT_EVERY)]
    result = pd.concat(blocks)
    result['actual_var'], result['actual_change'] = make_targets(market)
    result.to_csv(args.out / 'backtest.csv')
    print(f'{len(result)}일 예측을 {args.out / "backtest.csv"}에 저장했습니다.')

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    top.plot(annual_percent(result['actual_var']), label='Actual (next 7 trading days)', alpha=0.45)
    top.plot(annual_percent(result['model_var']), label='Model forecast', linewidth=1.8)
    top.set(title='QQQ volatility - test period', ylabel='Annualized volatility (%)')
    change = (np.exp(result[['low', 'high', 'actual_change']]) - 1) * 100
    bottom.fill_between(change.index, change['low'], change['high'], color='tab:orange', alpha=0.3, label='80% range')
    bottom.plot(change['actual_change'], label=f'Actual {HORIZON}-day change', linewidth=0.9)
    bottom.set(ylabel='Change (%)', xlabel='Forecast date')
    for ax in (top, bottom):
        ax.legend()
        ax.grid(alpha=0.4)
    fig.tight_layout()
    fig.savefig(args.out / 'backtest.png', dpi=120)


if __name__ == '__main__':
    main()
