"""변동성 모델 비교. 테스트 구간(2022-10-07 이후)은 처음부터 잘라내고 검증 구간만 사용한다."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
H = 7
d = pd.read_csv(Path(__file__).resolve().parent.parent / 'data/market.csv', index_col=0, parse_dates=True)
d = d[d.index < '2022-10-07']
o, h, l, c = (np.log(d[k]) for k in ('open', 'high', 'low', 'close'))
r = c.diff(); r2 = r ** 2
gap2 = (o - c.shift()) ** 2
rng = gap2 + .5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2  # Garman-Klass + 야간 변동
lv = lambda v: .5 * np.log(v + 1e-8)
F = {}
for k in (1, 5, 10, 22, 66): F[f'cc{k}'] = lv(r2.rolling(k).mean() + (1e-6 if k == 1 else 0))
for k in (1, 5, 10, 22, 66): F[f'gk{k}'] = lv(rng.clip(lower=1e-7).rolling(k).mean())
F['vix'] = np.log(d.vix); F['vxn'] = np.log(d.vxn); F['vix5'] = F['vix'].diff(5); F['vxn5'] = F['vxn'].diff(5)
F['neg5'] = r.clip(upper=0).rolling(5).sum(); F['ret22'] = c.diff(22)
X = pd.DataFrame(F)
target = r2.rolling(H).mean().shift(-H); y = lv(target)
ok = (X.notna().all(axis=1) & y.notna()).to_numpy(); rows = np.arange(len(d)); first = np.argmax(ok)
S = {'HAR(종가)': ['cc1', 'cc5', 'cc22', 'cc66'], 'HAR(고저가)': [f'gk{k}' for k in (1, 5, 10, 22, 66)], 'VIX': ['vix'], 'VXN': ['vxn']}
S['HAR+VXN'] = S['HAR(고저가)'] + ['vxn']; S['전체'] = list(X)
lin = lambda: make_pipeline(StandardScaler(), Ridge(10))
tree = lambda: ExtraTreesRegressor(200, max_depth=7, min_samples_leaf=30, max_features=.4, random_state=0, n_jobs=2)
hgb = lambda: HistGradientBoostingRegressor(max_iter=120, learning_rate=.04, max_leaf_nodes=8, min_samples_leaf=80, l2_regularization=10, random_state=0)
ew = lv(r2.ewm(alpha=.06).mean())
edges = np.linspace(first + int((len(d) - first) * .3), len(d) - H, 9).astype(int)
R = {}
for k in range(8):
    tr = np.flatnonzero(ok & (rows + H < edges[k])); te = np.arange(edges[k], edges[k + 1])
    P = {'고정': (np.full(len(tr), y.iloc[tr].mean()), np.full(len(te), y.iloc[tr].mean())),
         '최근 22일': (X.cc22.to_numpy()[tr], X.cc22.to_numpy()[te]), 'EWMA': (ew.to_numpy()[tr], ew.to_numpy()[te])}
    def add(n, m, cols):
        m = m.fit(X[cols].iloc[tr], y.iloc[tr]); P[n] = m.predict(X[cols].iloc[tr]), m.predict(X[cols].iloc[te])
    for n, cols in S.items(): add('선형 ' + n, lin(), cols)
    add('trees 전체', tree(), S['전체']); add('hgb 전체', hgb(), S['전체'])
    avg = lambda *n: tuple(np.mean([P[i][j] for i in n], 0) for j in (0, 1))
    P['선형+trees'] = avg('선형 전체', 'trees 전체'); P['선형+trees+hgb'] = avg('선형 전체', 'trees 전체', 'hgb 전체')
    t = target.to_numpy()
    for n, (a, b) in P.items():
        s = (t[tr] / np.exp(2 * a)).mean(); q = t[te] / (np.exp(2 * b) * s)  # 분산 편향 보정
        q = np.maximum(q, 1e-6)
        R.setdefault(n, []).append(((q - np.log(q) - 1).mean(), ((b - y.iloc[te]) ** 2).mean() ** .5, np.corrcoef(b, y.iloc[te])[0, 1] if b.std() > 1e-9 else 0))
print(d.index[edges[0]].date(), '~', d.index[-1].date()); print('QLIKE  logRMSE  상관 | 최근22일보다 QLIKE 낮은 구간/8')
B = np.array(R['최근 22일'])[:, 0]
for n, z in sorted(R.items(), key=lambda i: np.mean(np.array(i[1])[:, 0])): z = np.array(z); print(f'{n:16s}', z.mean(0).round(3), (z[:, 0] < B).sum())
