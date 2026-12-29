"""Train PAW on the whole less strict VitalDB cohort (seed 42): vitaldb_cv/models/all_structured_s42.pt.

Used by structured_posterior.py (VitalDB -> wearable transfer), paper_strict.py (strict windows without a fold
model) and export_theory_pretrained.py (pretrained/theory_vitaldb).

    PYTHONPATH="src;benchmarks" PPG2ECG_ONE_PER_SUBJECT=1 PPG2ECG_RESULTS=results/paper python benchmarks/train_paw_whole_cohort.py
"""
from devmodels import NOISY, RESULTS
from mixed_training import make
from ppg2ecg.dataset import load_cohort
from train_cnn_on_noisy import noisy_runs_table

if __name__ == "__main__":
    path = RESULTS / "vitaldb_cv" / "models" / "all_structured_s42.pt"
    if path.exists():
        print("exists:", path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        m = make("structured", 42).fit(noisy_runs_table(load_cohort(NOISY)))
        m.save(path)
        print("saved", path, m.loss, m.hidden)
