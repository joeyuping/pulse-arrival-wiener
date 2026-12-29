"""ppg2ecg: ECG-like beat timing and HRV from PPG.

A model of the beat-to-beat deviation between PPG systolic peaks and ECG R peaks,
from PPG inter-beat-interval context, corrects the PPG beat times; artifact-cleaned
intervals give ECG-like IBIs and HRV. Models: the theory filter (ppg2ecg.theory:
PPG beat time = ECG beat time + jitter, MMSE correction, posterior HRV; causal form in
ppg2ecg.theory_causal) and learned regressors (ppg2ecg.model). Waveform input passes a
validity gate first (ppg2ecg.quality).

The theory filter needs torch; import it from ppg2ecg.theory.
"""
from .dataset import Segment, build_table, load_cohort, load_segment
from .detection import detect_ecg_r, detect_ppg_peaks, match_ppg_to_ecg
from .hrv import compare_hrv, hrv_metrics
from .ibi import adaptive_med3, clean_and_smooth_ibi, clean_ibi, clean_ibi_nan, postprocess_ibi
from .model import DeviationModel
from .pipeline import CorrectionResult, correct_beat_times, process_ppg
from .quality import ecg_beat_quality, ppg_beat_quality

__version__ = "1.0.0"
