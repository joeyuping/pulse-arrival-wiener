# Reproducing the paper

Everything in the paper comes from the scripts in `benchmarks/`, run in the order of [`run_all.sh`](run_all.sh).
This page covers the setup, the data, and which script produces which table, figure and number.

## 1. Environment

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[paper]"                              # torch, onnx, vitaldb==1.6.0, wfdb, matplotlib, pytest
pytest                                                 # about 1 min with the strict cohort, 10 s without
```

The results in the paper were produced with Python 3.14, NumPy 2.4, scikit-learn 1.8, PyTorch 2.12 (CPU) and
vitaldb 1.6.0. Training is CPU-only; nothing needs a GPU.

## 2. Data

None of the data are redistributed here. All three sources are public.

| Cohort | Size | Source | Build | Default location (override) |
|---|---|---|---|---|
| Strict VitalDB | 427 windows, 412 patients, 107 MB | VitalDB, downloaded with `vitaldb==1.6.0` | `ppg2ecg gather --out data/strict_clean427` | `data/strict_clean427` (`PPG2ECG_STRICT`) |
| Less strict VitalDB | 902 windows, 884 patients, 480 MB | VitalDB | see below | `data/less_strict` (`PPG2ECG_LESS_STRICT`) |
| Wearable (Pulse Transit Time PPG) | 22 adults × sit/walk/run | PhysioNet | see below | `data/pulse_transit_time_ppg` (`PPG2ECG_PTT`) |

VitalDB: Lee *et al.*, *Sci. Data* 9, 279 (2022), <https://vitaldb.net>. Follow its data-use terms.

**Strict cohort.** `ppg2ecg gather` screens all 6,152 VitalDB cases (several hours) and writes files that are
bit-identical to the ones used in the paper; `data/strict_clean427/README.md` gives the QC rules and
`cohorts/strict_windows.txt` lists the 427 files. To download only those cases:

```bash
ppg2ecg gather --cases "$(sed -E 's/^case0*([0-9]+)_.*/\1/' cohorts/strict_windows.txt | paste -sd,)" --out data/strict_clean427
```

**Less strict cohort.** One random 300 s window per case (not in the first or last 5 min, seeded per case), kept if
at least 80% of the detected ECG and PPG beats pair one to one:

```bash
python cohorts/gather_vitaldb_random_interior_cohort.py --case-list-file cohorts/less_strict_used_caseids.txt \
    --random-seed 42 --min-retained-ratio 0.80 --outdir data/less_strict --metadata-prefix less_strict
python cohorts/check_cohort.py data/less_strict cohorts/less_strict_windows.txt
```

`less_strict_used_caseids.txt` holds the 902 cases that passed. Pass a list of every case ID to rerun the screening
itself. The window start depends only on the seed and the case ID, so the same windows are selected however the
cases are split into batches. `check_cohort.py` compares the result with the 902 files used in the paper.

**Wearable dataset.** Pulse Transit Time PPG Dataset v1.1.0 (Mehrgardt *et al.*, PhysioNet 2022,
<https://physionet.org/content/pulse-transit-time-ppg/1.1.0/>), about 3 GB:

```bash
wget -r -N -c -np -nH --cut-dirs=3 -P data/pulse_transit_time_ppg https://physionet.org/files/pulse-transit-time-ppg/1.1.0/
```

## 3. Run

```bash
bash reproduce/run_all.sh            # fast (default): writes everything to results/paper (PPG2ECG_RESULTS)
bash reproduce/run_all.sh all        # also retrain the black-box baselines
bash reproduce/run_all.sh fast paper_ext   # resume at the first step naming paper_ext
```

| Mode | What is trained | Time (12-core desktop CPU) |
|---|---|---|
| `fast` (default) | every PAW model: whole-cohort, 15 fold models, 44 leave-one-subject-out models, the ablations, extensions and transfer experiments (several hundred models); every PAW result, table and figure recomputed from the data | about 45 min |
| `all` | additionally the baselines: gradient boosting, CNNs, adaptive linear models, Kubios-style and endpoint-regression comparisons | several hours (the CNNs dominate) |

PAW has 40 parameters, so one model trains in under a minute on one core; the runner trains models in parallel,
one per core (`PPG2ECG_JOBS`, default all cores; `PPG2ECG_TORCH_THREADS=1`). In `fast` mode the baselines the
PAW results are compared with come from [`baselines/`](baselines) (7.7 MB): the patient-fold models of the
adaptive linear, learned adaptive and CNN correctors (`vitaldb_cv/models/f*`), and their scores
(`vitaldb_cv/by_window.csv`, `strict_eval/by_case.csv`, `wearable_loso/by_record.csv`). They are copied into
`$PPG2ECG_RESULTS` unless already there; `all` regenerates them.

Each script caches the models it trains, so a rerun only recomputes what is missing. Retraining uses fixed seeds,
but PyTorch is not bit-reproducible across versions and thread counts. For PAW (linear parameter map) this does
not matter: a fresh `fast` run gave every PAW number of the paper (strict 1.37 ms, Tables II–IV) and the
linear-map rows of Tables S1 and S5 to within 0.07 ms. The MLP rows of Table S1 are the exception: an MLP map is
non-convex, float32 rounding differences send it to a different optimum, and its entries can move by up to about
0.5 ms between runs (on the wearable data, by several ms for single records). The conclusion drawn from them,
no consistent gain over the linear map, holds in every run. `paper_cohorts.py` downloads the VitalDB clinical table
(age, sex, ASA, …) from `api.vitaldb.net` on its first run and caches it in `data/vitaldb_clinical.csv`
(`PPG2ECG_CLINICAL`).

## 4. Where each result comes from

Paths are relative to `results/paper/`. Table and figure numbers follow the JBHI manuscript (main text) and the Supplementary Material in `docs/`.

| Paper item | Script(s) | Output |
|---|---|---|
| **Table I** cohort characteristics | `paper_cohorts.py` | `paper/cohorts.csv` |
| Constant baselines (Tables II, III) and all comparisons of PAW with other methods | `paper_significance.py` | `paper/constant.csv`, `paper/significance.csv` |
| **Table S7** predictions of the model and their tests | `paper_theory_checks.py` (whiteness, spectrum, inflation law), `paper_half_beats.py` (bias of MMSE beats vs beat train), `structured_v2.py` (learned γ), `paper_hyper_ablation.py` (fixed vs adapted gain), `paper_param_check.py` (learned vs measured σ², ρ), `reverse_transfer.py` (two-way transfer), `causal_eval.py` (AUC) | `paper/theory_checks.csv`, `paper/jitter_spectrum.csv`, `paper/half_beats_strict.csv`, `structured_v2/by_case_gamma_linear.csv`, `paper/hyper_ablation/`, `paper/param_check.csv`, `reverse_transfer/`, `causal_theory/` |
| **Fig. 1** the observation that motivates the model (PPG interval vs delay change vs ECG interval) | `paper_motivation.py` | `paper/motivation.csv`, `paper/figures/motivation.pdf` |
| **Fig. 2** the model and the filter in spectra (the two recordings of Fig. 1, parameters measured from their ECG) | `paper_model_figure.py` | `paper/figures/model_spectra.pdf` |
| **Fig. 3** measurement-model tests | `paper_theory_checks.py` → `paper_figures.py` | `paper/figures/theory_test.pdf` |
| **Fig. 4** bias of HRV from MMSE beats vs the HRV beat train | `paper_strict.py`, `structured_posterior.py` → `paper_figures.py` | `paper/figures/posterior_bias.pdf` |
| **Table II** (left), **Table S8** strict cohort (held-out patients) | baselines: `strict_eval.py` (fold models of `vitaldb_cv.py`); PAW: `paper_strict.py` | `strict_eval/by_case.csv`, `paper/strict_theory_by_case.csv` |
| **Table II** (right) less strict cohort, end to end, by rhythm | `structured_posterior.py` (cv), `theory_frequency.py` (LF/HF), `causal_eval.py` (causal form), `vitaldb_cv.py` + `external_reasonable80.py` (baselines, uncorrected, median-3), `vitaldb_cv_e2e.py` (all models end to end against the NN-edited ECG) | `structured_posterior/cv_by_window.csv`, `vitaldb_cv_e2e/by_window.csv`, `theory_frequency/errors.csv`, `causal_theory/vitaldb_by_window.csv`, `vitaldb_cv/by_window.csv`, `external_reasonable80/` |
| **Table III**, **Fig. S2** wearable data, both trainings | VitalDB-trained: `ptt_external.py`, `structured_posterior.py` (wearable); wearable-trained (LOSO): `ptt_loso.py`, `vitaldb_cv.py` (wearable part), `structured_posterior.py`; gate: `quality_eval.py`; auto-adapted row (causal, PPG only): `paper_jitter_estimators.py autoadapt` then `autoadapt_online`; uncorrected reference: `wearable_loso.py` → `paper_figures.py` | `ptt_external/`, `ptt_loso/`, `wearable_loso/by_record.csv`, `structured_posterior/wearable_by_record.csv`, `paper/jitter_estimators/autoadapt_online.csv`, `quality/`, `paper/figures/wearable.pdf` |
| **Table IV** comparison with published methods (Results); not in `run_all.sh`: needs PPG-DaLiA, BIDMC, the authors' code of Demirel & Holz and Rho et al. (see each script's docstring) and, to train the translation networks, a GPU | `waveform_translation.py` (U-Net, CardioGAN-style), `dalia_eval.py` + `demirel_holz_score.py dalia` (Demirel & Holz on DaLiA), `rho_cnn_dae.py` (Rho et al.), `bidmc_eval.py` + `demirel_holz_score.py bidmc` (BIDMC) | `waveform_translation/summary.csv`, `dalia/by_window.csv`, `dalia/demirel_holz_*.csv`, `rho_cnn_dae/`, `bidmc/` |
| Transfer in both directions (Results), pooled training (S4) | `reverse_transfer.py` | `reverse_transfer/vitaldb_by_window.csv`, `reverse_transfer/wearable_by_record.csv` |
| **Table S9** wearable frequency-domain HRV | `theory_frequency.py` (wearable part) | `theory_frequency/errors.csv` |
| **Table S10** size and latency | `paw_timing.py` (PAW), `benchmark_models.py deploy` (baselines) | console, `deploy_profile.csv` |
| Pretrained models | `train_paw_whole_cohort.py`, `export_theory_pretrained.py` | `pretrained/theory_{vitaldb,wearable}.{npz,pt,json}` |
| **S1** causal form, **S2** validity gate | `causal_eval.py`, `quality_eval.py`, `structured_posterior.py` (gate part) | `causal_theory/`, `quality/` |
| **S3** processing stages on the wearable data | `wearable_decomposition.py` | `quality/wearable_decomposition.csv` |
| **S4**, **Table S1** parameter-map size and input statistics | `paper_hyper_ablation.py`, `paper_half_loss.py` → `paper_tables_ext.py`; `paper_stat_ablation.py` (statistics), `paper_identity_check.py` (Eq. 9, learned map, transfer offsets), `paper_ecg_refine.py` (ECG reference timing noise), `paper_jitter_estimators.py` (training-free jitter estimates, auto-adaptation: `autoadapt`, `autoadapt_online`, `selfadapt_halves`, `selfadapt_reverse`), `paper_ecg_jitter.py` (jitter-like component of the ECG reference) | `paper/hyper_ablation/`, `paper/half_loss/`, `paper/tables/model_size.tex`, `paper/stat_ablation/`, `paper/identity_check/`, `paper/ecg_refine/`, `paper/jitter_estimators/`, `paper/ecg_jitter/` |
| **S5**, **Table S2** all NeuroKit2 indices from PRV, MMSE intervals and the HRV beat train | `paper_all_indices.py` | `paper/all_indices/summary.csv`, `paper/tables/all_indices.tex` |
| **S6**, **Tables S3--S5**, **Fig. S1** HF excess of PRV, mechanical-ventilation jitter and the coloured-jitter filter (future work); physiological extensions | `paper_coloured_jitter.py` (Tables S3, S4, Fig. S1); `paper_ext.py` (uses `theory_ext.py`), `paper_coupling_check.py` → `paper_tables_ext.py` | `paper/coloured_jitter/`, `paper/figures/ventilator_jitter.pdf`, `paper/ext/`, `paper/coupling_check.csv`, `paper/tables/physiology.tex` |
| **S7**, **Table S6** black-box learners, Kubios, endpoint regression | `benchmark_models.py compare`, `extra_models.py`, `calibrated_linear.py`, `sota_baselines.py`, `paper_strict_cv.py` (PAW rows) | `compare_summary.csv`, `extra_models_summary.csv`, `sota_baselines/`, `paper/strict_cv_theory_by_case.csv` |
| **S8**, **Tables S7--S10**, **Fig. S2** evaluation details, learned exponent and parameters, full strict table, wearable frequency domain, deployment | see Table II (left), Table III, Table S9, Table S10 rows above; learned exponent and parameters: `paper_strict.py`, `paper_identity_check.py` | as above |

## 5. Environment variables

| Variable | Meaning | `run_all.sh` sets |
|---|---|---|
| `PPG2ECG_RESULTS` | output directory for results and cached models | `results/paper` |
| `PPG2ECG_ONE_PER_SUBJECT` | one window per VitalDB patient | `1` |
| `PPG2ECG_POST` | interval post-processing after correction: `clean`, `median3` or `none` | `clean` |
| `PPG2ECG_STRICT`, `PPG2ECG_LESS_STRICT`, `PPG2ECG_PTT` | data locations | defaults under `data/` |
| `PPG2ECG_EXTRA_WINDOWS` | several windows per VitalDB patient, only for the first estimator check of S4 (skipped without them) | default `data/extra_windows` |
| `PPG2ECG_CLINICAL` | VitalDB clinical table (cached download) | default `data/vitaldb_clinical.csv` |
| `PPG2ECG_JOBS` | parallel workers (models trained or windows scored at once) | number of cores |
| `PPG2ECG_TORCH_THREADS` | PyTorch threads per worker | `1` |
| `SP_JOBS`, `CE_JOBS`, `QE_JOBS`, … | per-script override of `PPG2ECG_JOBS` | — |
