"""Convert time/flux CSV to two views and run the trained detector."""
import argparse,json
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from pathlib import Path
from model import windows,predict
ROOT=Path(__file__).resolve().parent

def fold(times,fluxes,period,epoch,hours):
    duration=hours/24
    if not (np.isfinite([period,epoch,hours]).all() and 0<duration<period/2):
        raise ValueError('Use a positive period in days and duration in hours shorter than half an orbit.')
    data=pd.DataFrame({'t':times,'f':fluxes}).replace([np.inf,-np.inf],np.nan).dropna()
    data=data.sort_values('t').drop_duplicates('t')
    t,f=data.t.to_numpy(),data.f.to_numpy()
    if len(t)<100 or np.ptp(t)<period: raise ValueError('Need at least 100 measurements spanning one period.')
    phase=(t-epoch+period/2)%period-period/2
    keep=np.zeros(len(t),bool)
    clean=np.zeros(len(t))
    for seg in np.split(np.arange(len(t)),np.where(np.diff(t)>0.6)[0]+1):
        if len(seg)<20: continue
        out=seg[np.abs(phase[seg])>duration*.7]
        if len(out)<10: continue
        filled=np.interp(t[seg],t[out],f[out])
        width=int(max(2,4*duration)/np.median(np.diff(t[seg])))|1
        trend=median_filter(filled,size=min(width,len(seg)//2*2+1),mode='nearest')
        if np.any(trend<=0): raise ValueError('Supply positive brightness in linear flux units.')
        clean[seg]=f[seg]/trend-1
        keep[seg]=True
    phase,signal=phase[keep],clean[keep]
    if np.sum(abs(phase)<duration/2)<5: raise ValueError('Insufficient in-transit measurements.')
    def view(span,n,width):
        centers=np.linspace(-span/2+width/2,span/2-width/2,n)
        vals=np.full(n,np.nan)
        for i,c in enumerate(centers):
            selected=signal[abs(phase-c)<=width/2]
            if len(selected): vals[i]=np.median(selected)
        valid=np.isfinite(vals)
        if valid.mean()<.5:raise ValueError('Insufficient phase coverage.')
        vals=np.interp(centers,centers[valid],vals[valid])
        vals-=np.median(vals)
        if vals.min()>=0: raise ValueError('No measurable dip.')
        return vals/-vals.min()
    return view(period,2001,period/2001),view(min(8*duration,period),201,.16*duration)

def score(g,l):
    with np.load(ROOT/'weights.npz') as weights:
        w=[weights[k] for k in weights.files]
    return float(predict([windows(g[None,:],10),windows(l[None,:],1)],w)[0])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    for key in ['period','epoch','hours']: parser.add_argument('--'+key,type=float,required=True)
    parser.add_argument('--out',default='observation.json')
    a=parser.parse_args()
    df=pd.read_csv(a.csv)
    g,l=fold(df.time,df.flux,a.period,a.epoch,a.hours)
    obj=dict(global_view=g.tolist(),local_view=l.tolist(),score=score(g,l))
    Path(a.out).write_text(json.dumps(obj))
    print('CNN candidate score:',obj['score'])
