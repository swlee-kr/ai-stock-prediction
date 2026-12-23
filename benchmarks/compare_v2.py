"""2차 비교: 수익률 혼합/종목 통합 학습, 예상 변동폭. 앞 80%만 사용 (테스트 구간은 보지 않음)."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'benchmarks/v2'))
from predict import make_features
H = 7
d = pd.read_csv(ROOT / 'data/total_after.csv', parse_dates=['날짜'])
split = int(len(d) * .8)
d = d.iloc[:split]  # 테스트 구간 제거
T = 'QQQ ETF'
X = make_features(d, T); lp = np.log(d[T]); r = lp.diff(); y = lp.shift(-H) - lp
first = int(X.notna().all(axis=1).idxmax())
edges = np.linspace(first + int((split - first) * .3), split, 9).astype(int)
trees = lambda n=200, leaf=50: ExtraTreesRegressor(n, max_depth=5, min_samples_leaf=leaf, max_features=.4, random_state=0, n_jobs=2)
ridge = lambda a: make_pipeline(StandardScaler(), Ridge(a))
peers = [T, 'S&P 500 ETF', '러셀 2000 ETF', '다우 존스 ETF']
panel = {c: (make_features(d, c), np.log(d[c]).shift(-H) - np.log(d[c])) for c in peers}

# 변동폭: 앞으로 7일 실현 변동성(로그)
rv = lambda k: np.log(np.sqrt((r ** 2).rolling(k).mean()) + 1e-4)
fut = np.log(np.sqrt((r ** 2).rolling(H).mean().shift(-H)) + 1e-4)
V = pd.DataFrame({'rv1': np.log(r.abs() + 1e-3), 'rv5': rv(5), 'rv10': rv(10), 'rv22': rv(22), 'rv66': rv(66),
                  'vix': np.log(d['VIX 지수']), 'vix5': np.log(d['VIX 지수']).diff(5),
                  'neg5': r.clip(upper=0).rolling(5).sum()})
P, W = {}, {}
def pinball(a, q, t): e = a - q; return np.maximum(t * e, (t - 1) * e).mean()
for k in range(8):
    tr = np.arange(first, edges[k] - H); te = np.arange(edges[k], edges[k + 1] - H)
    a = y[te].to_numpy(); mu = y[tr].mean()
    f = {'naive': np.zeros(len(te)), 'drift': np.full(len(te), mu)}
    f['trees'] = trees().fit(X.loc[tr], y[tr]).predict(X.loc[te])
    w = 1 / np.exp(V['rv22'][tr]) ** 2
    f['trees_volweight'] = trees().fit(X.loc[tr], y[tr], sample_weight=w).predict(X.loc[te])
    f['trees_panel'] = trees(leaf=200).fit(np.vstack([panel[c][0].loc[tr] for c in peers]), np.concatenate([panel[c][1][tr] for c in peers])).predict(X.loc[te].to_numpy())
    f['ridge1e4'] = ridge(1e4).fit(X.loc[tr], y[tr]).predict(X.loc[te])
    for n in ('trees', 'trees_volweight', 'trees_panel'):
        f[n + '+drift'] = (f[n] + mu) / 2
    f['mix'] = (f['trees'] + f['ridge1e4'] + mu) / 3
    for n, p in f.items():
        e = np.exp(p - a) - 1
        P.setdefault(n, []).append((abs(e).mean() * 100, (e ** 2).mean() ** .5 * 100, ((p > 0) == (a > 0)).mean() * 100))
    s = {'고정 폭(기준)': np.full(len(te), fut[tr].mean()), '최근 22일 변동성': V['rv22'][te].to_numpy(), 'VIX만': ridge(1).fit(V.loc[tr, ['vix']], fut[tr]).predict(V.loc[te, ['vix']]),
         '선형(HAR+VIX)': ridge(1).fit(V.loc[tr], fut[tr]).predict(V.loc[te]), 'trees': trees().fit(V.loc[tr], fut[tr]).predict(V.loc[te])}
    s['선형+trees'] = (s['선형(HAR+VIX)'] + s['trees']) / 2
    base = {'고정 폭(기준)': np.full(len(tr), fut[tr].mean()), '최근 22일 변동성': V['rv22'][tr].to_numpy(), 'VIX만': ridge(1).fit(V.loc[tr, ['vix']], fut[tr]).predict(V.loc[tr, ['vix']]),
            '선형(HAR+VIX)': ridge(1).fit(V.loc[tr], fut[tr]).predict(V.loc[tr]), 'trees': trees().fit(V.loc[tr], fut[tr]).predict(V.loc[tr])}
    base['선형+trees'] = (base['선형(HAR+VIX)'] + base['trees']) / 2
    for n in s:
        z = (y[tr].to_numpy() - mu) / np.exp(base[n]); lo, hi = np.quantile(z, [.1, .9])
        l, h = mu + lo * np.exp(s[n]), mu + hi * np.exp(s[n])
        W.setdefault(n, []).append((np.corrcoef(s[n], fut[te])[0, 1] if np.std(s[n]) > 1e-9 else 0, ((s[n] - fut[te]) ** 2).mean() ** .5,
                                    (pinball(a, l, .1) + pinball(a, h, .9)) * 100, ((a >= l) & (a <= h)).mean() * 100))
print('수익률 예측: MAPE, RMSPE, 방향%, drift보다 RMSPE가 낮은 구간 수/8')
D = np.array(P['drift'])[:, 1]
for n, z in P.items(): z = np.array(z); print(f'{n:22s}', z.mean(0).round(3), (z[:, 1] < D).sum())
print('변동폭 예측: 상관, 로그RMSE, 80% 구간 손실(낮을수록 좋음), 80% 구간 적중률')
for n, z in W.items(): print(f'{n:16s}', np.array(z).mean(0).round(3))
