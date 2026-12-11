from pathlib import Path
import json,numpy as np
root=Path(__file__).resolve().parent
examples=json.loads((root/'examples.json').read_text())
if (root/'kepler90.json').exists(): examples.append(json.loads((root/'kepler90.json').read_text()))
with np.load(root/'weights.npz') as w: weights=[w[k].tolist() for k in w.files]
page=(root/'demo.template').read_text()
for key,value in [('EXAMPLES_HERE',examples),('WEIGHTS_HERE',weights),('THRESHOLD_HERE',json.loads((root/'metrics.json').read_text())['cnn']['threshold'])]:
    page=page.replace(key,json.dumps(value,separators=(',',':'),allow_nan=False))
(root/'Exoplanet_Finder.html').write_text(page)
