"""Download public AstroNet folded Kepler curves and NASA DR24 metadata."""
from pathlib import Path
import json, urllib.request, struct
import pandas as pd
import numpy as np
from tfrecord import example_pb2

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
TABLE = ('https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select%20'
         'kepid,tce_plnt_num,tce_period,tce_duration,tce_depth,av_training_set'
         '%20from%20q1_q17_dr24_tce&format=csv')

def fetch(url,path):
    if path.exists(): return
    tmp = path.with_suffix('.part')
    urllib.request.urlretrieve(url,tmp)
    tmp.replace(path)

def load():
    DATA.mkdir(exist_ok=True)
    fetch(TABLE,DATA/'catalog.csv')
    table = pd.read_csv(DATA/'catalog.csv').set_index(['kepid','tce_plnt_num'])
    rows,global_views,local_views = [],[],[]
    for name,id_ in json.loads((ROOT/'shards.json').read_text()).items():
        path = DATA/name
        fetch('https://drive.usercontent.google.com/download?export=download&confirm=t&id='+id_,path)
        with path.open('rb') as stream:
            while header := stream.read(12):
                size = struct.unpack('<Q',header[:8])[0]
                if size > 1_000_000: raise ValueError(f'Invalid shard {name}')
                example = example_pb2.Example.FromString(stream.read(size))
                if len(stream.read(4)) != 4: raise ValueError('Truncated record')
                f = example.features.feature
                def number(key):
                    values = f[key].WhichOneof('kind')
                    return getattr(f[key],values).value[0]
                star,event = int(number('kepid')),int(number('tce_plnt_num'))
                row = table.loc[(star,event)]
                label = f['av_training_set'].bytes_list.value[0].decode()
                if label != row.av_training_set: raise ValueError('Catalog label mismatch')
                rows.append((star,event,label,row.tce_period,row.tce_duration,row.tce_depth))
                for key,out in [('global_view',global_views),('local_view',local_views)]:
                    out.append(np.array(f[key].float_list.value,dtype='f'))
    return (pd.DataFrame(rows,columns=['star','event','label','period','duration','depth']),
            np.stack(global_views),np.stack(local_views))
