"""변동성 예측에 쓰는 시장 데이터 수집. Yahoo Finance만 쓰므로 API 키가 필요 없다."""
import time

import pandas as pd
import yfinance as yf

START = '2001-01-01'
ATTEMPTS = 4


def download(ticker, wait=5):
    """한 종목을 받는다. 실패하면 간격을 늘려 가며 다시 시도하고, 끝까지 안 되면 멈춘다."""
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(wait * attempt)
        raw = yf.download(ticker, start=START, auto_adjust=True, progress=False,
                          threads=False, multi_level_index=False)
        if raw is not None and not raw.empty and raw['Close'].notna().any():
            return raw
    raise RuntimeError(f'{ticker} 데이터를 {ATTEMPTS}번 시도했지만 받지 못했습니다.')


def fetch_market():
    """QQQ의 시가·고가·저가·종가와 VIX, VXN(나스닥 100 변동성 지수)을 거래일 기준으로 돌려준다."""
    # 여러 종목을 동시에 받으면 yfinance 캐시가 잠겨 일부가 빠질 수 있어 하나씩 받는다.
    qqq, vix, vxn = (download(t) for t in ('QQQ', '^VIX', '^VXN'))
    df = pd.DataFrame({
        'open': qqq['Open'], 'high': qqq['High'], 'low': qqq['Low'], 'close': qqq['Close'],
        'vix': vix['Close'], 'vxn': vxn['Close'],
    })
    df.index = df.index.tz_localize(None).rename('date')
    # QQQ가 거래된 날만 남기고, 지수가 비어 있는 날은 직전 값을 쓴다.
    df = df[df['close'].notna()]
    # 아직 장이 끝나지 않은 날의 값은 확정된 것이 아니므로 뺀다.
    now = pd.Timestamp.now(tz='America/New_York')
    if now.hour < 17:
        df = df[df.index < now.tz_localize(None).normalize()]
    df[['vix', 'vxn']] = df[['vix', 'vxn']].ffill()
    return df
