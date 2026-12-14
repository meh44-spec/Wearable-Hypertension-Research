import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, precision_score, recall_score
import statsmodels.api as sm
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay
import sys
root=Path(sys.argv[1] if len(sys.argv)>1 else 'data')
def read(name):
    return pd.read_sas(next(root.glob(name+'*.xpt')),format='xport')
d,b,bp,q,a=[read(n) for n in ['DEMO_H','BMX_H','BPX_H','BPQ_H','PAXDAY_H']]
m=d[['SEQN','RIDAGEYR','RIAGENDR']].merge(b[['SEQN','BMXBMI']],on='SEQN',how='left').merge(bp,on='SEQN',how='left')
for name,prefix in [('sbp','BPXSY'),('dbp','BPXDI')]:
    m[name]=m[[prefix+str(i) for i in range(1,5)]].mean(axis=1)
m=m[m.RIDAGEYR>=18].dropna(subset=['BMXBMI','sbp','dbp'])
v=a[a.PAXDAYD.isin([str(i).encode() for i in range(2,9)]) & (a.PAXTMD>=1440) & ((a.PAXWWMD+a.PAXSWMD)>=1200) & a.PAXMTSD.notna()]
def sample(v):
    act=v.groupby('SEQN').PAXMTSD.agg(['mean','count']).query('count>=4')
    z=m.merge(act,on='SEQN').merge(q[['SEQN','BPQ020','BPQ040A','BPQ050A']],on='SEQN',how='left')
    high=(z.sbp>=140)|(z.dbp>=90)
    known=(z.BPQ020==2)|(z.BPQ040A==2)|z.BPQ050A.isin([1,2])
    z=z[known|high].copy(); z['htn']=((z.sbp>=140)|(z.dbp>=90)|(z.BPQ050A==1)).astype(int)
    z['female']=(z.RIAGENDR==2).astype(int);z['activity1000']=z['mean']/1000
    return z
z=sample(v); cols=[['RIDAGEYR','female','BMXBMI'],['RIDAGEYR','female','BMXBMI','activity1000']]
def model(): return make_pipeline(StandardScaler(),LogisticRegression(C=1e6,max_iter=1000))
def metrics(y,p,w=None): return [roc_auc_score(y,p,sample_weight=w),accuracy_score(y,p>=.5,sample_weight=w),brier_score_loss(y,p,sample_weight=w),precision_score(y,p>=.5,sample_weight=w),recall_score(y,p>=.5,sample_weight=w)]
print('Sample',len(z),z.htn.sum());print(z[['RIDAGEYR','BMXBMI','mean','sbp','dbp']].describe())
tr,te=train_test_split(z,test_size=.25,random_state=42,stratify=z.htn)
for c in cols:
    p=model().fit(tr[c],tr.htn).predict_proba(te[c])[:,1];print('Holdout',metrics(te.htn,p));print(sm.Logit(z.htn,sm.add_constant(z[c])).fit(disp=0).summary())
cv=StratifiedKFold(5,shuffle=True,random_state=42)
for label,s,y in [('Primary',z,z.htn),('130/80',z,((z.sbp>=130)|(z.dbp>=80)|(z.BPQ050A==1)).astype(int)),('Strict',sample(v[v.PAXQFD<.01]),None)]:
    if y is None:y=s.htn
    ps=[cross_val_predict(model(),s[c],y,cv=cv,method='predict_proba')[:,1] for c in cols]
    print(label,len(s),y.sum(),[metrics(y,p) for p in ps])
    if label=='Primary':
        for sex in [0,1]:
            ix=s.female==sex;print('Sex',sex,[roc_auc_score(y[ix],p[ix]) for p in ps])
        rng=np.random.default_rng(42); yy=y.to_numpy(); delta=[]
        for i in range(1000):
            ix=rng.integers(0,len(y),len(y));delta.append(roc_auc_score(yy[ix],ps[1][ix])-roc_auc_score(yy[ix],ps[0][ix]))
        print('Fixed prediction bootstrap',np.quantile(delta,[.025,.975]))
        for p,n in zip(ps,['Traditional','Wearable']): RocCurveDisplay.from_predictions(y,p,name=n,ax=plt.gca())
        plt.tight_layout();plt.savefig('roc.png',dpi=180);plt.close()
w=z.merge(d[['SEQN','WTMEC2YR']],on='SEQN')
for c in cols:
    p=np.zeros(len(w))
    for tr,te in cv.split(w,w.htn):
        wt=w.WTMEC2YR.iloc[tr];fit=model().fit(w[c].iloc[tr],w.htn.iloc[tr],logisticregression__sample_weight=wt/wt.mean());p[te]=fit.predict_proba(w[c].iloc[te])[:,1]
    print('Weighted',metrics(w.htn,p,w.WTMEC2YR))
