"""Find a periodic dip in a CSV and score its shape with the saved CNN."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter
from score import fold, score


def discover(frame, minimum=1., maximum=30.):
    frame = frame[['time', 'flux']].replace([np.inf, -np.inf], np.nan).dropna()
    frame = frame.sort_values('time').drop_duplicates('time')
    t, f = frame.time.to_numpy(), frame.flux.to_numpy()
    if len(t) < 100 or np.any(f <= 0):
        raise ValueError('Supply at least 100 positive linear flux measurements.')
    maximum = min(maximum, np.ptp(t) / 2)
    if not 0.25 <= minimum < maximum:
        raise ValueError('Period bounds require at least two cycles and a minimum of 0.25 days.')
    segments = np.split(np.arange(len(t)), np.where(np.diff(t) > .6)[0]+1)
    flux = np.full(len(t), np.nan)
    for ix in segments:
        if len(ix) >= 20:
            width = min(301, max(3,int(2 / np.median(np.diff(t[ix]))) | 1), (len(ix)-1)|1)
            flux[ix] = f[ix]/median_filter(f[ix], size=width, mode='nearest') - 1
    good = np.isfinite(flux)
    if good.sum() < 100:
        raise ValueError('Too few measurements after splitting observing gaps.')
    bls = BoxLeastSquares(t[good],flux[good])
    durations = np.array([.05,.1,.2,.35])
    durations = durations[durations < minimum/2]
    periods = 1 / np.linspace(1/maximum, 1/minimum, 24000)
    result = bls.power(periods,durations,oversample=5)
    peak = np.argmax(result.power)
    period,epoch,hours = float(result.period[peak]),float(result.transit_time[peak]),24*float(result.duration[peak])
    g,l = fold(t,f,period,epoch,hours)
    return dict(period_days=period,epoch_days=epoch,duration_hours=hours,score=score(g,l),
                global_view=g.tolist(),local_view=l.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('--min-period',type=float,default=1.)
    parser.add_argument('--max-period',type=float,default=30.)
    parser.add_argument('--out',default='observation.json')
    args = parser.parse_args()
    result = discover(pd.read_csv(args.csv),args.min_period,args.max_period)
    Path(args.out).write_text(json.dumps(result,allow_nan=False))
    print({k:v for k,v in result.items() if not k.endswith('_view')})
