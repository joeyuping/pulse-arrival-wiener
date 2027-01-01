# PAW: heart rate variability from PPG

A pulse reaches the finger or wrist with a delay that varies from beat to beat. Heart rate variability (HRV) computed from the pulses
of a photoplethysmogram (PPG) is therefore too large, above all RMSSD and HF power. The **pulse-arrival Wiener (PAW) filter** corrects
this. It follows from a model of the measurement: pulse time = heartbeat time + delay predicted by the pulse shape + jitter.

It has two outputs:

- **beat times**, the most accurate estimate of when the heart beat (up to a constant delay), and
- the **HRV train**, intervals with the variability of the heartbeats. HRV from the beat times alone would be too small.

Paper: Y. P. Chang and S.-N. Yu, *Bridging PRV and HRV with a Pulse-Arrival Wiener Filter: A Measurement Model for Heart Rate
Variability from Photoplethysmography* (manuscript). Version 2 replaces version 1, whose results used a pairing of pulses and heartbeats
that was often one beat off on the surgical monitors.

## Results in brief

Typical RMSSD error (median, percent of the ECG value) in people who were not used for training:

| | Uncorrected | 3-beat median filter | PAW, pulse times | PAW, full | CNN with pulse shape |
|---|---|---|---|---|---|
| Learned numbers | | | 28 | 197 | 21,793 |
| Surgery, 2,977 patients | 85 | 34 | 24 | **17** | 17 |
| Finger clip at rest and exercising, 22 adults, trained on surgery only | 103 | 24 | 22 | 16 | **10** |
| Wrist in daily life, 15 adults, trained on surgery only | 141 | 48 | 37 | **26** | 29 |
| *Pulses timed at their steepest upstroke:* surgery | 90 | 36 | 22 | **16** | 16 |
| Finger clip | 19 | 14 | **8** | 10 | 12 |
| Wrist | 82 | 28 | **23** | 26 | 26 |

- **On wearables, time the pulses at the steepest upstroke** and use the filter for pulse times (`upstroke_paw_intervals`). The peak is a poor
  timing point there; with the upstroke, pulse shape gives no significant gain.
- On the finger clip the gain over a 3-beat median filter comes from rest (sitting: 7.5 against 16 %); during walking and running the two do not
  differ clearly. At the wrist, over the same beats, the full filter is worse than the CNN with pulse shape (20 against 14 %).
- In surgery the full filter is slightly better than the CNN (16.7 against 17.5 %, p < 0.001). On the wearables the two do not differ significantly.
- SDNN is within 3 %. HF power stays about 30 % too large, and LF/HF is not usable.
- The full filter made RMSSD worse in 14 % of patients, mostly where the uncorrected PPG was already right.
- RMSSD is right for most people, not for everyone: 95 % of surgical patients lie between 0.5 and 2.4 times the ECG value.
- In an irregular rhythm the filter for pulse times removes true irregularity (RMSSD error 35 % against 18 % uncorrected, 194 patients). Pulse shape
  largely prevents this (18 %), but where many beats are irregular the uncorrected PPG is better. Atrial fibrillation was not tested as such.

## Install

```bash
pip install -e .              # use the trained filters (NumPy, SciPy, pandas, NeuroKit2)
pip install -e ".[paper]"     # training and all experiments (adds PyTorch, wfdb, vitaldb, matplotlib)
```

## Use

```bash
paw predict recording.npz                  # keys ppg, fs
paw predict recording.csv --fs 100         # column ppg (waveform) or ppg_time_s (pulse times)
paw predict wrist.npz --polarity as_recorded --gate --model pretrained/upstroke_paw_intervals.npz   # wearable: known orientation, reject noisy segments
```

```python
from paw import PAW, correct_ppg, correct_beats

r = correct_ppg(PAW.load("pretrained/upstroke_paw_intervals.npz"), ppg, fs=100)   # wearables; monitors: upstroke_paw_full.npz
r.hrv()                       # HRV from the HRV train (NeuroKit2); r.prv(): without correction
r.beats                       # per pulse: time_s, deviation_ms, beat_time_s, hrv_ibi_ms, raw_ibi_ms
r.windows                     # per five minutes: jitter (ms), jitter-to-HRV ratio rho, usable share

r = correct_beats(PAW.load("pretrained/paw_intervals.npz"), pulse_times_s)      # no waveform
```

Set `ppg_polarity` if you know the sensor. The automatic choice (skewness) was wrong for the wrist sensor of PPG-DaLiA.
`paw.causal.causal` is the causal form for pulse times (three beats of delay).

## Reproduce the paper

```bash
python reproduce.py --tables     # tables, figures and all numbers from results/; seconds, no data
python reproduce.py --check      # packages and raw data
python reproduce.py              # everything from the raw data, about three hours of training on two CPU cores plus data preparation
```

| In the paper | Script |
|---|---|
| Beats and pairing | `benchmarks/prepare_beats.py` |
| Training, both outputs | `benchmarks/train.py` |
| HRV of all methods (NeuroKit2) | `benchmarks/score.py` |
| Tests of the model, examples | `benchmarks/theory.py`, `benchmarks/examples.py` |
| Causal form, computing time | `benchmarks/extras.py` |
| Tables, figures, numbers | `benchmarks/paper.py` |

The CNN and the calibrated linear model come from <https://github.com/joeyuping/PPG-beat-timing-correction>; `results/scores.csv.gz` holds
their scores, and `results/scores_points.csv.gz` all methods with pulses timed on the upstroke (`PAW_TIMING_POINT=slope` in `prepare_beats.py`). Data (public, not included; folders can be changed in `benchmarks/data.py`):

- **VitalDB** (<https://vitaldb.net>): `python cohorts/download_vitaldb_windows.py`, with `vitaldb==1.6.0`
- **Pulse Transit Time PPG** v1.1.0 (<https://physionet.org/content/pulse-transit-time-ppg/1.1.0/>) in `data/pulse_transit_time_ppg`
- **PPG-DaLiA** (<https://archive.ics.uci.edu/dataset/495/ppg+dalia>) in `data/PPG_FieldStudy`; only NumPy arrays are read from its pickles

Not yet run end to end from freshly downloaded raw data: the published numbers start from beats prepared with the same functions.

## Layout

```
src/paw/model.py      the filter: parameters, beat times, HRV train, training
src/paw/causal.py     causal form for pulse times
src/paw/shape.py      pulse landmarks and shape;  pairing.py  heartbeats and pulses;  recording.py  training data
src/paw/correct.py    waveform or pulse times -> beats and HRV;  cli.py  command line
```

`pytest` runs in seconds on synthetic recordings.

## License

MIT for the code (see [`LICENSE`](LICENSE)). The trained filters and result files derive from the datasets above; check their terms before
commercial use. Research software, not a medical device.
