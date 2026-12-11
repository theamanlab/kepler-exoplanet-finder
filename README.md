# Exoplanet Finder

[Try the demo](https://theamanlab.github.io/kepler-exoplanet-finder/)

On 987 held-out stars, the CNN detected 319 of 359 labeled candidates, with 74 false alarms.

![Kepler-90 observation scored by the detector](docs/kepler90.png)
Open **Exoplanet_Finder.html** in a browser. It runs offline. Choose a Kepler observation to see the full orbit, a close-up of the expected transit, and the neural network's score. Eight held-out examples cover true positives, true negatives, false positives, and missed candidates. The ninth example runs on independently processed Kepler-90 observations.

## What the model does

Given an already detected periodic signal with a known period, epoch, and duration, the detector ranks whether its brightness pattern resembles a DR24 planet candidate. Signals classified as astrophysical false positives or non-transiting phenomena form the negative class. The score is uncalibrated. It neither searches for unknown periods nor establishes that a planet exists.

## Independent-star evaluation

All 15,737 labeled AstroNet curves were joined to NASA's DR24 catalog by Kepler ID and signal number. All original shards were pooled and repartitioned by star using seed 42. Training used 12,624 signals from 7,891 stars. Validation used 1,569 from 987 stars. The final test used 1,544 from 987 different stars, including 359 planet candidates. Training, validation and test star IDs were checked for overlap.

| Model | ROC AUC | Average precision | Precision | Recall |
|---|---:|---:|---:|---:|
| Gradient boosting on period, duration and depth | 0.941 | 0.804 | 71.7% | 84.7% |
| Two-view convolutional network | 0.972 | 0.879 | 81.2% | 88.9% |

The CNN found 319 candidates, missed 40, and flagged 74 negatives. The baseline found 304 candidates, missed 55, and flagged 120 negatives. Average precision is threshold independent. For precision and recall each model used its own validation F1-maximizing threshold. The CNN checkpoint maximized validation average precision over 20 epochs. The test set was scored after these choices. These figures describe the published preprocessed DR24 data on one star-grouped split. The custom CSV preprocessing has a separate smoke test and does not inherit those metrics.

## Score a real observation

Python 3.12 was used. From the extracted project folder:

```sh
python -m pip install -r requirements.txt
python score.py Kepler90_flux.csv.gz --period 331.603 --epoch 140.48 --hours 14.49 --out observation.json
```

Open the JSON using **Score your own observation** in the demo. The supplied Kepler-90 example scores about 0.691 against the validation threshold of 0.466. This demonstration uses catalog event 1. It is not a rediscovery of Kepler-90i or an additional independent test-set result.

For another observation, provide CSV columns named **time** and **flux**. Times and period must be in days, with epoch in the same time reference as the data. Flux must be positive linear brightness. Filter poor-quality measurements first. The CLI masks expected transit windows during trend estimation, divides by a local trend, folds at the supplied period and creates normalized global and local views. It checks phase coverage. Irregular sampling, dilution, other transits and period errors can change a score. The original training preprocessing used AstroNet's detrending and binning pipeline.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python train.py
python kepler90.py
python build_demo.py
```

The first command downloads ten public AstroNet shards plus the NASA catalog into data/. The second downloads 14 long-cadence FITS files for KIC 11442793 from MAST's public S3 mirror and extracts 44,744 finite quality-zero PDCSAP measurements. The compressed CSV already included in this package supports offline inference after dependencies are installed.

model.py implements two trainable 1D convolution branches, pooled into eight orbital regions each, followed by a tanh hidden layer and a sigmoid score. train.py trains with binary cross-entropy gradients and Adam. Both branches use only brightness shapes. The baseline uses only period, duration and depth. Catalog predictions and labels are excluded from model inputs. The browser runs the saved CNN weights directly and recomputes scores for uploaded observations.

metrics.json contains exact evaluation results. held_out_predictions.csv lists each test event, its catalog label and both model scores. weights.npz and baseline.joblib contain the trained models.

## Data and attribution

- [Shallue & Vanderburg, Identifying Exoplanets with Deep Learning (2018)](https://doi.org/10.3847/1538-3881/aa9e09)
- [AstroNet data preparation and published folded curves](https://github.com/google-research/exoplanet-ml/tree/master/exoplanet-ml/astronet)
- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) · table q1_q17_dr24_tce
- [Kepler data at MAST](https://archive.stsci.edu/missions-and-data/kepler) · public calibrated long-cadence photometry

## Automatic period search (v2)

Run `python discover.py lightcurve.csv` with columns time (days) and flux (positive linear brightness). It detrends contiguous observations, uses box least squares to search 24,000 trial frequencies over 1–30 days, and scores the strongest dip with the trained CNN. Open the resulting observation.json in the demo. Override the interval with --min-period and --max-period. Period aliases, stellar variability and sparse coverage can produce false peaks. The evaluation above applies to classification with supplied ephemerides. Blind-search recovery on a representative sample has not been measured.
