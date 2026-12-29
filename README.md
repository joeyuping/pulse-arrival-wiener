# PAW: beat timing and HRV from PPG

Photoplethysmography (PPG) gives pulse rate variability (PRV), not heart rate variability (HRV). Each pulse reaches
the sensor after a pulse arrival time that fluctuates from beat to beat. That fluctuation enters every PPG interval
differenced, so PRV keeps the mean heart rate and slow variability but inflates RMSSD and high-frequency power by
√(1 + ρ), where ρ is the jitter-to-HRV ratio.

This library implements the **pulse-arrival Wiener (PAW) filter**, the optimal correction under that measurement
model. Its 40 trainable parameters map six PPG interval statistics to the filter's gain for each window. It has two
outputs:

- **MMSE beat times**, ECG-aligned up to a constant, for timing; and
- an **HRV beat train** (the PPG intervals passed through the square root of the Wiener gain), with an unbiased
  spectrum. Every HRV index is computed from it with standard formulas.

HRV computed from the MMSE beats alone would be biased low by construction.

```
PPG waveform ─► validity gate ─► systolic peaks ─► PAW ─┬─► MMSE beat times             (timing)
                                                        └─► G^½ HRV beat train ─► HRV   (RMSSD, SDNN, LF/HF, ...)
```

Paper: Y. P. Chang and S.-N. Yu, *Bridging PRV and HRV with a Pulse-Arrival Wiener Filter: A Measurement Model for
Heart Rate Variability from Photoplethysmography* (submitted). Preliminary version: IEEE EMBS BSN 2026.

## Results in brief

Median or mean absolute RMSSD error (ms) against an ECG reference, patients or subjects held out:

| Data | Uncorrected PRV | Constant* | PAW |
|---|---|---|---|
| Strict VitalDB cohort, 412 anesthetized patients (mean) | 8.23 | 1.72 | 1.37 |
| Less strict VitalDB cohort, 884 patients, sinus windows (median) | 5.52 | 1.92 | 1.24 |
| Wearable, 22 healthy adults, sit / walk / run (median, wearable-trained) | 5.9 / 71.4 / 36.3 | 6.8 / 3.8 / 5.2 | 1.9 / 9.5 / 4.6 |
| same, with the waveform validity gate | | | 1.9 / 3.6 / 3.1 |

\* The median ECG value of the other patients, or of the other subjects in the same activity. While walking, no method was
significantly better than this constant, so do not rely on individual RMSSD values there.

Models transfer according to the jitter-to-HRV ratio of their training data. A filter trained on anesthetized
patients underestimates the resting HRV of healthy adults, and a filter trained on healthy adults overestimates the
HRV of anesthetized patients. Use the pretrained model whose training population matches yours (below), or retrain.

## Install

```bash
pip install -e .                 # inference: NumPy PAW, gate, HRV (numpy, scipy, sklearn, neurokit2, onnxruntime)
pip install -e ".[theory]"       # + torch: train PAW, causal form with parameter overrides
pip install -e ".[paper]"        # + everything needed to reproduce the paper (see reproduce/README.md)
```

Python ≥ 3.10.

## Quick start

```bash
# PPG waveform (.npz with 'ppg' and 'fs', or .csv with a 'ppg' column + --fs) -> beats.csv + hrv.json
ppg2ecg predict recording.npz

# clinical (anesthetized) PPG, plus the causal form with ectopic-beat / irregular-rhythm flags
ppg2ecg predict recording.npz --model pretrained/theory_vitaldb.npz --causal

# beat times you already have (.csv with a 'ppg_time_s' column)
ppg2ecg predict beats.csv
```

```python
import neurokit2 as nk
from ppg2ecg import process_ppg, correct_beat_times
from ppg2ecg.model import load_model
from ppg2ecg.theory_causal import causal_hrv

m = load_model("pretrained/theory_wearable.npz")   # NumPy only, 3 KB
res = process_ppg(m, ppg_waveform, fs=500)          # validity gate -> peaks -> PAW
res.corrected_times_s                               # MMSE beat times (timing output)
res.hrv()                                           # every HRV index, from the HRV beat train (NeuroKit2)
nk.hrv_time(res.neurokit())                         # or any NeuroKit2 HRV function on the same intervals
                                                    #   (nonlinear / entropy indices: not validated)
res.coverage()                                      # fraction of the recording those intervals cover
res.valid, res.quality                              # gate decision per beat / per 8 s segment

res = correct_beat_times(m, ppg_beat_times_s)       # if you have beat times already
c = causal_hrv(m, res.ppg_times_s)                  # beat-by-beat fixed-lag Kalman form
c["hrv"], c["event"], c["irregular"]
```

## Pretrained models

| File | Trained on | Use for |
|---|---|---|
| `pretrained/theory_wearable.npz` / `.pt` (default) | 22 healthy adults, finger clip, sitting, walking, running | awake people, wearables |
| `pretrained/theory_vitaldb.npz` / `.pt` | 884 surgical patients, clinical finger oximeter, mostly under general anesthesia | clinical monitoring |
| `pretrained/cnn_rmssdloss.onnx`, `calibrated_linear.onnx` | strict VitalDB cohort | baselines of the paper |

`.npz` is NumPy-only inference (`ppg2ecg.theory_numpy`); `.pt` is the same model in PyTorch, for training and
parameter overrides. The two agree to float32 precision. The `.json` model cards give the training details and the
held-out errors. On one CPU thread the filter needs about 0.4 ms per output per five-minute window (NumPy), and the
causal form about 60–80 µs per beat (`benchmarks/paw_timing.py`).

## Reproducing the paper

See [`reproduce/README.md`](reproduce/README.md): environment, how to obtain and rebuild the three datasets (none is
redistributed here), `reproduce/run_all.sh`, and a table mapping every table, figure and number of the paper to the
script and output file that produce it. With the data in place, `bash reproduce/run_all.sh` retrains every PAW
model and recomputes every PAW result, table and figure in about 45 minutes on a 12-core desktop CPU; the
black-box baselines it compares against are shipped in `reproduce/baselines/` (`run_all.sh all` retrains them too).

## Layout

```
src/ppg2ecg/
  theory.py          PAW filter: measurement model, Wiener gain, HRV beat train, training (torch)
  theory_numpy.py    NumPy-only PAW inference
  theory_causal.py   causal fixed-lag Kalman form with ectopic-beat and irregular-rhythm detection
  quality.py         waveform validity gate
  detection.py       ECG R peaks (NeuroKit2), PPG systolic peaks, ECG<->PPG matching
  ibi.py, hrv.py     interval cleaning; HRV indices by NeuroKit2 (hrv.py only formats the input)
  pipeline.py        waveform -> gate -> beat times -> corrected beats + HRV
  vitaldb_cohort.py  strict cohort download + QC (`ppg2ecg gather`)
  model.py, cnn.py, calibrated.py, features.py, dataset.py, evaluation.py   baselines and evaluation
  cli.py             `ppg2ecg gather | cv | train | predict`
benchmarks/          every experiment of the paper (see reproduce/README.md)
cohorts/             less strict cohort builder, window lists of both VitalDB cohorts
reproduce/           instructions, run_all.sh, baselines/ (baseline fold models and scores for the fast mode)
pretrained/          PAW models and baselines, with model cards
data/                vitaldb_case_subject.csv (case -> patient map); cohorts are built here
tests/               pytest; data-dependent tests skip when the strict cohort is absent
```

## Limitations

- Trained on finger PPG only: a clinical oximeter during surgery and a finger clip on healthy young adults. Wrist PPG was tested
  on one daily-life dataset (PPG-DaLiA), where the validity gate kept 31% of each window. Older ambulatory adults and long-term
  free-living recordings were not studied.
- Accuracy depends on the training population's jitter-to-HRV ratio (see above).
- While walking, PAW was not shown to beat a constant.
- In irregular rhythms PAW treats genuine irregularity as jitter. The causal form flags such windows; report their
  HRV as unreliable rather than corrected.

## Citation

```bibtex
@article{chang_paw,
  author  = {Chang, Yu Ping and Yu, Sung-Nien},
  title   = {Bridging {PRV} and {HRV} with a Pulse-Arrival {W}iener Filter: A Measurement Model for
             Heart Rate Variability from Photoplethysmography},
  note    = {Submitted},
  year    = {2026}
}
```

## License

MIT (see [`LICENSE`](LICENSE)). The license covers the code and the pretrained models. The datasets are not part
of this repository; VitalDB and the PhysioNet Pulse Transit Time PPG dataset have their own terms of use.
