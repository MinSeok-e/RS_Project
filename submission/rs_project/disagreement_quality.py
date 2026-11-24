"""Historical quality prediction from context and recommendation disagreement."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

def features(ranks,mask,pop):
    assert len(ranks)==2 and all(v.shape==(*mask.shape,3) for v in ranks)
    columns=[];means=[];stds=[];tops=[];n=mask.sum(1)
    assert (n>20).all()
    for r in ranks:
        mean=r.mean(2);center=(mean-(mean*mask).sum(1,keepdims=True)/n[:,None])*mask;std=np.sqrt((center**2).sum(1)/n).clip(1e-12);order=np.argsort(-np.where(mask,mean,-np.inf),axis=1,kind='stable');top=order[:,:20];best=np.take_along_axis(mean,order[:,:21],1);tp=np.take_along_axis(pop,top,1)
        columns.extend([np.take_along_axis(r.std(2),top,1).mean(1)/std,(best[:,19]-best[:,20])/std,np.log1p(tp).mean(1),((tp>=1)&(tp<=5)).mean(1)])
        means.append(mean);stds.append(std);tops.append(top)
    overlap=np.array([len(set(a)&set(b))/20 for a,b in zip(*tops)]);gap=(np.abs(means[0]-means[1])*mask).sum(1)/n/((stds[0]+stds[1])/2);columns.extend([overlap,gap]);out=np.column_stack(columns);assert np.isfinite(out).all();return out

def fit_gate(x,y,users,n_users):
    fold=np.empty(n_users,int)
    for f,ids in enumerate(np.array_split(np.random.default_rng(257).permutation(n_users),3)):fold[ids]=f
    def build(alpha):return HistGradientBoostingRegressor(loss='squared_error',max_iter=100,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=100,early_stopping=False,random_state=264,l2_regularization=alpha)
    cv=[]
    for alpha in [.1,1.,10.]:
        pred=np.zeros_like(y);assigned=np.zeros(len(y),int)
        for f in range(3):
            tr=fold[users]!=f;held=~tr;assert not set(users[tr])&set(users[held]);m=build(alpha).fit(x[tr],y[tr]);pred[held]=m.predict(x[held]);assigned[held]+=1
        assert (assigned==1).all();cv.append(dict(alpha=alpha,mse=float(np.mean((pred-y)**2))))
    selected=min(cv,key=lambda row:row['mse']);m=build(selected['alpha']).fit(x,y)
    return dict(model=m,target_std=max(float(y.std()),1e-8)),cv

def weight(state,x):
    w=.5+.25*np.tanh(state['model'].predict(x)/state['target_std']);assert np.isfinite(w).all() and ((w>=.25)&(w<=.75)).all();return w
