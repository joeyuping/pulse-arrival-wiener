"""paw: heart rate variability from PPG with the pulse-arrival Wiener filter.

A pulse arrives with a delay that varies from beat to beat, which inflates short-term HRV. The filter follows from a model of
that measurement and has two outputs: the most accurate beat times, and a train of intervals with the right variability.
"""
from .correct import Result, correct_beats, correct_ppg
from .hrv import hrv_metrics
from .model import PAW, Parameters
from .shape import PulseTrain, pulse_landmarks, pulse_train

__version__ = "2.1.0"
