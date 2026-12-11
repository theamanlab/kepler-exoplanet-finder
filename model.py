"""Small two-view 1D convolutional network, implemented with NumPy."""
import numpy as np
from scipy.special import expit
from numpy.lib.stride_tricks import sliding_window_view

def windows(x, group):
    # Compress each view by block means, then take overlapping 5-bin windows.
    x = np.clip(np.asarray(x, dtype=np.float32), -5, 5)
    x = x[:, :x.shape[1] // group * group].reshape(len(x), -1, group).mean(2)
    return sliding_window_view(x, 5, axis=1).copy()

def initialize(rng):
    return [rng.normal(0, .35, (5, 12)).astype('f') for _ in range(2)] + [
        rng.normal(0, .08, (192, 24)).astype('f'), np.zeros(24,'f'),
        rng.normal(0,.15,24).astype('f'), np.zeros(1,'f')]

def forward(views, weights):
    features, cached = [], []
    for x,kernel in zip(views, weights[:2]):
        z = x @ kernel
        length = z.shape[1] // 8
        z = z[:, :8*length].reshape(len(x),8,length,12)
        features.append(np.maximum(z,0).mean(2).reshape(len(x),96))
        cached.append((x,z,length))
    f = np.concatenate(features,axis=1)
    hidden = np.tanh(f @ weights[2] + weights[3])
    return expit(hidden @ weights[4] + weights[5]), (cached,f,hidden)

def gradients(weights, cache, error):
    cached,f,h = cache
    dh = error[:,None] * weights[4] * (1-h*h)
    df = dh @ weights[2].T
    grads = []
    for i,(x,z,length) in enumerate(cached):
        dz = (df[:,i*96:(i+1)*96].reshape(len(x),8,1,12)/length)*(z>0)
        grads.append(x[:,:8*length].reshape(-1,5).T @ dz.reshape(-1,12))
    return grads + [f.T@dh,dh.sum(0),h.T@error,np.array([error.sum()])]

def predict(views, weights):
    return np.concatenate([forward([x[i:i+128] for x in views],weights)[0]
                           for i in range(0,len(views[0]),128)])
