import warnings; warnings.filterwarnings('ignore')
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(1)
from tensorflow.keras import layers as K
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
edges=np.linspace(first+int((split-first)*.4),split,6).astype(int)
res={}
def rec(name,k,p,te):
    a=y[te].to_numpy(); P=q[te].to_numpy(); fa=P*np.exp(a); fp=P*np.exp(p)
    res.setdefault(name,[]).append((np.abs(fp/fa-1).mean()*100,((fp/fa-1)**2).mean()**.5*100,((p>0)==(a>0)).mean()*100))
for k in range(5):
    tr=np.arange(first,edges[k]-H); te=np.arange(edges[k],edges[k+1]-H)
    rec('naive',k,np.zeros(len(te)),te); rec('drift',k,np.full(len(te),y[tr].mean()),te)
    mu,sd=X[price].iloc[first:tr[-1]].mean(),X[price].iloc[first:tr[-1]].std()
    Z=((X[price]-mu)/sd).clip(-5,5).to_numpy('float32'); L=30
    W=lambda ix: np.stack([Z[i-L+1:i+1] for i in ix])
    t=tr[L::2]; ym,ys=y[tr].mean(),y[tr].std(); P=[]
    for seed in (0,1):
        tf.keras.utils.set_random_seed(seed)
        i=K.Input((L,len(price))); h=K.Dense(32)(i); h=h+K.Embedding(L,32)(tf.range(L))
        h=K.LayerNormalization()(h+K.MultiHeadAttention(4,8,dropout=.2)(h,h)); h=K.LayerNormalization()(h+K.Dropout(.2)(K.Dense(32)(K.Dense(64,activation='relu')(h))))
        o=K.Dense(1,kernel_initializer='zeros')(K.Dropout(.3)(K.GlobalAveragePooling1D()(h)))
        m=tf.keras.Model(i,o); m.compile(tf.keras.optimizers.AdamW(3e-4,weight_decay=1e-2),'mse')
        m.fit(W(t),((y[t]-ym)/ys).to_numpy(),epochs=6,batch_size=64,verbose=0); P.append(m.predict(W(te),verbose=0)[:,0])
    p=np.mean(P,0)
    for sh in (1,.5): rec(f'transformer x{sh}',k,p*sh*ys+ym,te)
print('%-18s MAPE  RMSPE  Dir | MAPE by fold'%'')
for k,z in res.items(): z=np.array(z); print('%-18s %.3f %.3f %.1f |'%(k,*z.mean(0)),z[:,0].round(3))
