# strict_clean427: VitalDB strict-clean ECG/PPG cohort

427 segments, one per VitalDB case, each 300 s at 500 Hz, with 1:1 matched ECG R peaks and PPG systolic peaks.
There are 207,777 matched beats in total (median 490 per segment).

Each `caseXXXX_startSSSSSS_dur0300.npz` contains:

| key | type | meaning |
|---|---|---|
| `fs` | float | 500.0 |
| `ecg` | float32[150000] | `SNUADC/ECG_II` |
| `ppg` | float32[150000] | `SNUADC/PLETH` (as recorded, *not* polarity-corrected) |
| `ecg_r_idx` | int32[n] | ECG R-peak sample indices |
| `ppg_peak_idx` | int32[n] | PPG systolic-peak sample indices; `ppg_peak_idx[i]` belongs to `ecg_r_idx[i]` |
| `caseid`, `start_s` | int, float | VitalDB case ID and window start within the case |

`segments.csv` lists the QC values for every segment: beats, heart rate, ECG→PPG delay median/MAD/p95, maximum ECG IBI jump, and PPG IBI removal rate.

## How it was built

`ppg2ecg gather` (`src/ppg2ecg/vitaldb_cohort.py`) screened all 6,152 VitalDB cases with both tracks, excluding cases 20, 38, 102 and 136. It scanned non-overlapping 300 s windows in the first hour of each case and kept the best window per case that passed every strict QC rule:
- ≥99.5% finite samples on both signals, and HR 35–140 bpm on both.
- Exact one-to-one ECG↔PPG peak match, with at most 2 unmatched detections per signal and only at the segment edges.
- The ECG IBI cleaner removes nothing, and no adjacent ECG IBI jump exceeds 180 ms.
- Median ECG→PPG delay 120–500 ms, MAD ≤ 25 ms, and p95 deviation ≤ 90 ms.
- PPG IBI artifact rate ≤ 3%.

Screening found 905 passing windows in 427 cases.

**Reproducibility:** re-running the strict QC on the raw waveforms here reproduces every saved peak index for all 427 segments (`tests/test_cohort_reproduction.py` spot-checks this). A live rebuild from VitalDB with `vitaldb==1.6.0` gives bit-identical files. Note that `vitaldb` 1.7.x returns recordings shifted by a few hundred milliseconds, so it selects slightly different peaks.

## Source and terms

Data are from the VitalDB open dataset (<https://vitaldb.net>): Lee H-C *et al.*, "VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients", *Scientific Data* 9, 279 (2022). Follow VitalDB's data-use terms when using or redistributing these segments.
