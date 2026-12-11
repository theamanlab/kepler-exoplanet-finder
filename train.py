from pathlib import Path
import json, joblib
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_curve,
                             precision_score, recall_score, confusion_matrix)
from model import windows, initialize, forward, gradients, predict
from prepare import load, ROOT

def cut(y,s):
    p,r,t = precision_recall_curve(y,s)
    return float(t[np.argmax((2*p*r/(p+r+1e-12))[:-1])])

def run():
    frame,g,l = load()
    assert frame.label.isin(['PC','AFP','NTP']).all() and not frame.duplicated(['star','event']).any()
    assert np.isfinite(g).all() and np.isfinite(l).all()
    rng = np.random.default_rng(42)
    groups = frame.star
    def split(ids,frac):
        a,b = next(GroupShuffleSplit(n_splits=1,test_size=frac,random_state=42).split(ids,groups=groups.iloc[ids]))
        return ids[a],ids[b]
    pool,test = split(np.arange(len(frame)),.1)
    train,val = split(pool,1/9)
    sets = [set(groups.iloc[ix]) for ix in (train,val,test)]
    assert all(sets[i].isdisjoint(sets[j]) for i,j in [(0,1),(0,2),(1,2)])
    y = (frame.label=='PC').to_numpy().astype('f')
    x = frame[['period','duration','depth']].to_numpy()
    base = HistGradientBoostingClassifier(random_state=42).fit(x[train],y[train])
    bv,bt = (base.predict_proba(x[ix])[:,1] for ix in (val,test))
    views = [windows(g,10),windows(l,1)]
    def take(ix): return [v[ix] for v in views]
    w = initialize(rng)
    m,v = [np.zeros_like(a) for a in w],[np.zeros_like(a) for a in w]
    step,best = 0,-1
    for epoch in range(20):
        order = rng.permutation(train)
        for i in range(0,len(train),96):
            ix = order[i:i+96]
            s,cache = forward(take(ix),w)
            ds = gradients(w,cache,(s-y[ix])/len(ix))
            step += 1
            for j,d in enumerate(ds):
                m[j] = .9*m[j]+.1*d
                v[j] = .999*v[j]+.001*d*d
                w[j] -= .002*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        ap = average_precision_score(y[val],predict(take(val),w))
        if ap > best: best,bestw,bestepoch = ap,[a.copy() for a in w],epoch+1
    cv,ct = predict(take(val),bestw),predict(take(test),bestw)
    report = {'split':{k:{'events':len(ix),'stars':len(ss),'candidates':int(y[ix].sum())}
                       for k,ix,ss in zip(['train','validation','test'],[train,val,test],sets)},
              'best_epoch':bestepoch}
    for name,vs,ts in [('baseline',bv,bt),('cnn',cv,ct)]:
        threshold = cut(y[val],vs)
        pred = ts>=threshold
        report[name] = dict(threshold=threshold,roc_auc=roc_auc_score(y[test],ts),
                            average_precision=average_precision_score(y[test],ts),
                            precision=precision_score(y[test],pred),recall=recall_score(y[test],pred),
                            confusion=confusion_matrix(y[test],pred).tolist())
    (ROOT/'metrics.json').write_text(json.dumps(report,indent=2,default=int))
    np.savez(ROOT/'weights.npz',*bestw)
    joblib.dump(base,ROOT/'baseline.joblib')
    held = frame.iloc[test].copy()
    held['baseline_score'],held['cnn_score'] = bt,ct
    held.to_csv(ROOT/'held_out_predictions.csv',index=False)
    examples=[]
    for actual,decision in [(1,1),(0,0),(0,1),(1,0)]:
        eligible=np.flatnonzero((y[test]==actual)&((ct>=report['cnn']['threshold'])==decision))
        if len(eligible):
            for pos in eligible[:2]:
                j=test[pos]
                examples.append(dict(star=int(groups[j]),event=int(frame.event[j]),label=frame.label[j],
                                     score=float(ct[pos]),global_view=g[j].tolist(),local_view=l[j].tolist()))
    (ROOT/'examples.json').write_text(json.dumps(examples,separators=(',',':')))
    print(json.dumps(report,indent=2,default=int))
if __name__=='__main__': run()
