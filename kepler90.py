"""Reproduce the Kepler-90 archive example from calibrated MAST FITS files."""
import concurrent.futures, urllib.request, xml.etree.ElementTree as ET
import json
from astropy.io import fits
import pandas as pd
from prepare import DATA,ROOT,fetch
from score import fold,score

def main():
    base='https://stpubdata.s3.amazonaws.com/'
    prefix='kepler/public/lightcurves/0114/011442793/kplr'
    with urllib.request.urlopen(base+'?list-type=2&prefix='+prefix) as stream:
        keys=[k.text for k in ET.parse(stream).findall('.//{*}Key') if k.text.endswith('_llc.fits')]
    def read(k):
        path=DATA/k.split('/')[-1]
        fetch(base+k,path)
        with fits.open(path) as hdus:
            d=hdus[1].data
            good=d['SAP_QUALITY']==0
            return pd.DataFrame({'time':d['TIME'][good].astype(float),'flux':d['PDCSAP_FLUX'][good].astype(float)})
    DATA.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool: df=pd.concat(pool.map(read,keys)).dropna()
    df.to_csv(DATA/'kepler90.csv',index=False)
    # DR24 catalog event 1, epoch in BKJD, period in days, duration in hours.
    g,l=fold(df.time,df.flux,331.603,140.48,14.49)
    obj=dict(star=11442793,event=1,label='PC',score=score(g,l),global_view=g.tolist(),local_view=l.tolist(),
             files=len(keys),measurements=len(df))
    (ROOT/'kepler90.json').write_text(json.dumps(obj))
    print(len(keys),len(df),obj['score'])
if __name__=='__main__':main()
