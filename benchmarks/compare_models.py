import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, sys
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
d=pd.read_csv('data/total_after.csv',parse_dates=['날짜'])
H=7; q=d['QQQ ETF']; lp=np.log(q); r=lp.diff()
F={}
for k in (1,5,10,20,60,120): F[f'ret{k}']=lp.diff(k)
F['vol20']=r.rolling(20).std(); F['vol60']=r.rolling(60).std(); F['volratio']=F['vol20']/F['vol60']
F['ma50']=lp-lp.rolling(50).mean(); F['ma200']=lp-lp.rolling(200).mean()
F['dd']=lp-lp.rolling(250,min_periods=60).max()
v=np.log(d['VIX 지수']); F['vix']=v; F['vix5']=v.diff(5); F['vixrel']=v-v.rolling(60).mean()
for n,c in dict(gold='금 가격',dxy='달러 인덱스',iwm='러셀 2000 ETF',dia='다우 존스 ETF',spy='S&P 500 ETF').items():
    x=np.log(d[c]); F[n+'5']=x.diff(5); F[n+'20']=x.diff(20)
for n,c in dict(y2='2년 만기 미국 국채 수익률',y10='10년 만기 미국 국채 수익률',ff='기준금리',un='실업률',bei='10년 기대 인플레이션율',mort='30년 고정금리 모기지').items(): F['d_'+n]=d[c].diff(20)
F['spread']=d['장단기 금리차']; F['stress']=d['금융스트레스지수']; F['sent']=d['미시간대 소비자 심리지수'].diff(60)
F['cpi']=np.log(d['소비자 물가지수']).diff(250)
X=pd.DataFrame(F); y=lp.shift(-H)-lp
n=len(d); split=int(n*.8)
first=int(X.dropna().index[0]); print('rows',n,'first',first,'split',split,d['날짜'][split].date(),X.shape)
price=['ret1','ret5','ret20','ret60','vol20','volratio','ma50','ma200','dd','vix','vix5','vixrel']
sets={'price':price,'all':list(X)}
M={'ridge1e2':lambda:make_pipeline(StandardScaler(),Ridge(1e2)),'ridge1e3':lambda:make_pipeline(StandardScaler(),Ridge(1e3)),'ridge1e4':lambda:make_pipeline(StandardScaler(),Ridge(1e4)),
'hgb':lambda:HistGradientBoostingRegressor(max_iter=100,learning_rate=.03,max_leaf_nodes=6,min_samples_leaf=100,l2_regularization=10,random_state=0),
'trees':lambda:ExtraTreesRegressor(300,max_depth=5,min_samples_leaf=50,max_features=.4,random_state=0,n_jobs=2)}
edges=np.linspace(first+int((split-first)*.4),split,6).astype(int)
res={}
def rec(name,k,p,te):
    a=y[te].to_numpy(); P=q[te].to_numpy(); fa=P*np.exp(a); fp=P*np.exp(p)
    res.setdefault(name,[]).append((np.abs(fp/fa-1).mean()*100,((fp/fa-1)**2).mean()**.5*100,((p>0)==(a>0)).mean()*100))
for k in range(5):
    tr=np.arange(first,edges[k]-H); te=np.arange(edges[k],edges[k+1]-H)
    rec('naive',k,np.zeros(len(te)),te); rec('drift',k,np.full(len(te),y[tr].mean()),te)
    for s,c in sets.items():
        for m,f in M.items(): rec(f'{m}/{s}',k,f().fit(X.loc[tr,c],y[tr]).predict(X.loc[te,c]),te)
print('%-18s MAPE  RMSPE  Dir | MAPE by fold'%'')
for k,z in res.items(): z=np.array(z); print('%-18s %.3f %.3f %.1f |'%(k,*z.mean(0)),z[:,0].round(3))
