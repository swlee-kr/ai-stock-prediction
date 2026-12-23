"""매일 장 마감 후 실행: 새 예측을 기록하고, 7거래일이 지난 예측을 채점한다.

predictions/log.csv    예측 원본. 한 번 기록한 줄은 고치지 않는다.
predictions/scores.csv 결과가 나온 예측의 채점 (매번 다시 계산)
predictions/README.md  최신 예측과 누적 성적
"""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from market import fetch_market
from model import HORIZON, annual_percent, forecast, make_targets, qlike

PREDICTIONS = Path(__file__).resolve().parent.parent / 'predictions'
MODEL_VERSION = 'har-vxn-1'


def append_forecast(market, log_path):
    """가장 최근 거래일 기준의 예측을 기록한다. 이미 기록한 날이면 아무것도 하지 않는다."""
    base_date = market.index[-1].strftime('%Y-%m-%d')
    if log_path.exists() and base_date in set(pd.read_csv(log_path)['base_date']):
        print(f'{base_date} 예측은 이미 기록되어 있습니다.')
        return
    n = len(market)
    row = forecast(market, n - 1, n)
    row.insert(0, 'base_date', base_date)
    row.insert(1, 'predicted_at_utc', datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S'))
    row.insert(2, 'model_version', MODEL_VERSION)
    row.insert(3, 'close', round(market['close'].iloc[-1], 2))
    row.to_csv(log_path, mode='a', header=not log_path.exists(), index=False)
    print(f'{base_date} 예측을 기록했습니다.')


def score(market, log):
    """7거래일이 지나 결과가 확정된 예측만 채점한다."""
    actual_var, actual_change = make_targets(market)
    dates = pd.to_datetime(log['base_date'])
    s = log[['base_date', 'model_version']].copy()
    s['actual_var'] = actual_var.reindex(dates).to_numpy()
    s['actual_change'] = actual_change.reindex(dates).to_numpy()
    s['model_loss'] = qlike(s['actual_var'], log['model_var'])
    s['recent_loss'] = qlike(s['actual_var'], log['recent_var'])
    s['in_range'] = s['actual_change'].between(log['low'], log['high'])
    return s.dropna().reset_index(drop=True)


def write_summary(log, scores, path):
    last = log.iloc[-1]
    low, high = (last['close'] * np.exp(last[k]) for k in ('low', 'high'))
    lines = [
        '# QQQ 변동성 예측 기록', '',
        '`etc/daily.py`가 자동으로 작성한다. 투자 조언이 아니다.', '',
        f'## 최신 예측 (기준일 {last["base_date"]})', '',
        f'- 앞으로 {HORIZON}거래일 변동성(연율): **{annual_percent(last["model_var"]):.1f}%**'
        f' (최근 22일 변동성으로만 예측하면 {annual_percent(last["recent_var"]):.1f}%)',
        f'- {HORIZON}거래일 뒤 80% 범위: **{low:.2f} ~ {high:.2f}달러** (기준일 종가 {last["close"]:.2f}달러)', '',
        '## 누적 성적', '',
    ]
    if scores.empty:
        lines.append(f'아직 채점할 예측이 없다. 첫 결과는 기록 후 {HORIZON}거래일 뒤에 나온다.')
    else:
        lines += [
            '| 채점한 예측 | 모델 QLIKE 손실 | 최근 22일 변동성 손실 | 80% 범위 적중률 |', '|---|---|---|---|',
            f'| {len(scores)}개 | {scores["model_loss"].mean():.3f} | {scores["recent_loss"].mean():.3f}'
            f' | {scores["in_range"].mean() * 100:.0f}% |', '',
            f'손실은 낮을수록 좋다. 예측 기간이 {HORIZON}거래일씩 겹치므로 실제 독립된 사례 수는 훨씬 적다.',
        ]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def run(market, folder):
    folder.mkdir(parents=True, exist_ok=True)
    append_forecast(market, folder / 'log.csv')
    log = pd.read_csv(folder / 'log.csv')
    scores = score(market, log)
    scores.to_csv(folder / 'scores.csv', index=False)
    write_summary(log, scores, folder / 'README.md')


if __name__ == '__main__':
    run(fetch_market(), PREDICTIONS)
