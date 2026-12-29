#!/usr/bin/env bash
# Reproduce every result of the paper, in dependency order. Run from the repository root:
#
#     bash reproduce/run_all.sh                 # fast (default): baselines from reproduce/baselines, PAW retrained
#                                               #   and every PAW result recomputed (~45 min on 12 cores)
#     bash reproduce/run_all.sh all             # also retrain the black-box baselines (several hours; CNNs)
#     bash reproduce/run_all.sh paw             # PAW stage only (baselines already in $PPG2ECG_RESULTS)
#     bash reproduce/run_all.sh fast paper_ext  # resume: skip the steps before the first one naming paper_ext
#
# Data (see reproduce/README.md): data/strict_clean427, data/less_strict, data/pulse_transit_time_ppg, or set
# PPG2ECG_STRICT / PPG2ECG_LESS_STRICT / PPG2ECG_PTT. Every script caches its trained models under
# $PPG2ECG_RESULTS, so an interrupted run resumes where it stopped.
set -euo pipefail
cd "$(dirname "$0")/.."

# PYTHONPATH separator: ';' on Windows (Git Bash), ':' elsewhere
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) SEP=';' ;; *) SEP=':' ;; esac
export PYTHONPATH="src${SEP}benchmarks" PYTHONUNBUFFERED=1
export PPG2ECG_ONE_PER_SUBJECT=1          # one window per VitalDB patient (412 strict, 884 less strict)
export PPG2ECG_POST=clean                 # interval cleaning after the correction (no median-3)
export PPG2ECG_RESULTS="${PPG2ECG_RESULTS:-results/paper}"
export PPG2ECG_JOBS="${PPG2ECG_JOBS:-$(nproc 2>/dev/null || echo 4)}"   # parallel workers (default: all cores)
export PPG2ECG_TORCH_THREADS=1            # one thread per worker: the models are tiny, parallelism is across models
mkdir -p "$PPG2ECG_RESULTS"
LOG="$PPG2ECG_RESULTS/run_all.log"
FROM="${1:-fast}"
RESUME="${2:-}"
case "$FROM" in fast|all|paw) ;; *) echo "usage: run_all.sh [fast|all|paw] [resume-at-step]"; exit 2 ;; esac

step() {
  if [ -n "$RESUME" ]; then case "$*" in *"$RESUME"*) RESUME= ;; *) return 0 ;; esac; fi
  echo "=== $(date +%H:%M:%S) $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"
}
py() { step python -W ignore "$@"; }

for d in "${PPG2ECG_STRICT:-data/strict_clean427}" "${PPG2ECG_LESS_STRICT:-data/less_strict}" "${PPG2ECG_PTT:-data/pulse_transit_time_ppg}"; do
  [ -e "$d" ] || { echo "missing data: $d (see reproduce/README.md)"; exit 1; }
done

if [ "$FROM" = fast ]; then
  # baseline artefacts the PAW stage compares against or reads (fold models of the adaptive linear, learned
  # adaptive and CNN correctors; their per-window / per-case scores); never overwrites existing files
  (cd reproduce/baselines && find . -type f) | while read -r f; do
    dst="$PPG2ECG_RESULTS/${f#./}"; dst="${dst%.gz}"
    [ -e "$dst" ] && continue
    mkdir -p "$(dirname "$dst")"
    case "$f" in *.gz) gzip -dc "reproduce/baselines/$f" > "$dst" ;; *) cp "reproduce/baselines/$f" "$dst" ;; esac
  done
  echo "=== $(date +%H:%M:%S) baselines from reproduce/baselines" | tee -a "$LOG"
  # re-score the cached baseline models with this code's HRV indices (NeuroKit2); no retraining
  py benchmarks/vitaldb_cv.py
  py benchmarks/strict_eval.py
elif [ "$FROM" = all ]; then
  # ---- 1. baselines: black-box correctors on the strict cohort (Table S3, strict table)
  py benchmarks/benchmark_models.py compare
  py benchmarks/benchmark_models.py deploy
  py benchmarks/extra_models.py
  py benchmarks/calibrated_linear.py
  py benchmarks/sota_baselines.py
  # ---- 2. baselines on the less strict cohort and the wearable data
  py benchmarks/vitaldb_cv.py                       # patient 5-fold CV models (CNN, calibrated, adaptive)
  py benchmarks/strict_eval.py                      # strict windows scored by fold models that never saw the patient
  py benchmarks/external_reasonable80.py
  py benchmarks/train_cnn_on_noisy.py
  py benchmarks/ptt_external.py                     # VitalDB-trained models on the wearable data
  py benchmarks/ptt_loso.py                         # wearable-trained baselines (leave one subject out)
  py benchmarks/wearable_loso.py                    # baselines end to end on the wearable data (Fig. 4 reference)
fi

# ---- 3. PAW: training, cross-validation, wearable LOSO, validity gate, pretrained models
py benchmarks/train_paw_whole_cohort.py
SP_PARTS=cv,wearable,gate py benchmarks/structured_posterior.py
SP_PARTS=gate SP_NOISE=robust py benchmarks/structured_posterior.py
py benchmarks/vitaldb_cv_e2e.py                      # less strict cohort end to end (all PPG peaks, NN-edited ECG)
py benchmarks/export_theory_pretrained.py           # writes pretrained/theory_*.{pt,npz,json}
py benchmarks/paw_timing.py

# ---- 4. PAW results: strict cohort, frequency domain, parameters, causal form, gate, processing stages
py benchmarks/paper_strict.py
py benchmarks/paper_strict_cv.py                    # PAW rows of Table S4 (within-strict CV)
py benchmarks/paper_all_indices.py                  # Table S2 (all NeuroKit2 indices)
py benchmarks/paper_half_beats.py
py benchmarks/theory_frequency.py
py benchmarks/paper_param_check.py
py benchmarks/causal_eval.py
py benchmarks/quality_eval.py
py benchmarks/wearable_decomposition.py
SV2_VARIANTS=slow_unbiased SV2_SEEDS=42,1,2 SV2_FILE=by_case_gamma_linear.csv py benchmarks/structured_v2.py

# ---- 5. measurement model and cohorts
py benchmarks/paper_cohorts.py
py benchmarks/paper_theory_checks.py
py benchmarks/paper_coupling_check.py

# ---- 6. supplementary analyses: parameter map size (Table S1), physiological extensions (Table S2)
py benchmarks/paper_hyper_ablation.py
py benchmarks/paper_hyper_ablation.py wearable
py benchmarks/paper_stat_ablation.py                # S4: input statistics of the parameter map
py benchmarks/paper_identity_check.py               # S4: identity (9), learned maps, transfer offsets
py benchmarks/paper_ecg_refine.py strict                # S4: ECG R-peak quantization
# "vitaldb" needs several windows per patient (PPG2ECG_EXTRA_WINDOWS); no other step reads its output
if [ -d "${PPG2ECG_EXTRA_WINDOWS:-data/extra_windows}" ]; then py benchmarks/paper_jitter_estimators.py vitaldb; fi
for m in wearable trains protocol recal recal_table recal_reverse recal_curve recal_scalefree          selfadapt selfadapt_reverse autoadapt selfadapt_halves autoadapt_online; do
  py benchmarks/paper_jitter_estimators.py $m            # S4, Table 5: training-free jitter, auto-adaptation
done
for m in vitaldb strict wearable ppg report; do
  py benchmarks/paper_ecg_jitter.py $m                   # S4, Discussion: jitter-like component of the ECG reference
done
py benchmarks/paper_half_loss.py
py benchmarks/paper_half_loss.py wearable
py benchmarks/paper_ext.py
py benchmarks/paper_tables_ext.py "$PPG2ECG_RESULTS/paper/tables"

# ---- 7. transfer in both directions and pooled training
py benchmarks/reverse_transfer.py

# ---- 8. constant baselines and significance tests
py benchmarks/paper_significance.py

# ---- 9. figures
py benchmarks/paper_motivation.py "$PPG2ECG_RESULTS/paper/figures"
py benchmarks/paper_model_figure.py "$PPG2ECG_RESULTS/paper/figures"
py benchmarks/paper_figures.py "$PPG2ECG_RESULTS/paper/figures"
echo "=== done: results in $PPG2ECG_RESULTS" | tee -a "$LOG"
