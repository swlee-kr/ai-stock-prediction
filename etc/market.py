"""변동성 예측에 쓰는 시장 데이터 수집. Yahoo Finance만 쓰므로 API 키가 필요 없다."""
import pandas as pd
import yfinance as yf

START = '2001-01-01'


def fetch_market():
    """QQQ의 시가·고가·저가·종가와 VIX, VXN(나스닥 100 변동성 지수)을 거래일 기준으로 돌려준다."""
    raw = yf.download(['QQQ', '^VIX', '^VXN'], start=START, auto_adjust=True, progress=False)
    df = pd.DataFrame({
        'open': raw['Open']['QQQ'], 'high': raw['High']['QQQ'],
        'low': raw['Low']['QQQ'], 'close': raw['Close']['QQQ'],
        'vix': raw['Close']['^VIX'], 'vxn': raw['Close']['^VXN'],
    })
    df.index = df.index.tz_localize(None).rename('date')
    if df['close'].isna().all():
        raise RuntimeError('QQQ 데이터를 받지 못했습니다.')
    # QQQ가 거래된 날만 남기고, 지수가 비어 있는 날은 직전 값을 쓴다.
    df = df[df['close'].notna()]
    # 아직 장이 끝나지 않은 날의 값은 확정된 것이 아니므로 뺀다.
    now = pd.Timestamp.now(tz='America/New_York')
    if now.hour < 17:
        df = df[df.index < now.tz_localize(None).normalize()]
    df[['vix', 'vxn']] = df[['vix', 'vxn']].ffill()
    return df
