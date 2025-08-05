"""Signal processing functions for resampling and alignment."""

import numpy as np
from scipy.interpolate import interp1d

def resample_signal(time, signal, target_fs=128.0):
    """Resample signal to target frequency using cubic interpolation."""
    time = np.asarray(time) - time[0]
    signal = np.asarray(signal)
    
    dt = 1.0 / target_fs
    time_resampled = np.arange(0, time[-1] + dt, dt)
    
    interpolator = interp1d(time, signal, kind='cubic', bounds_error=False, fill_value='extrapolate')
    signal_resampled = interpolator(time_resampled)
    
    fs_actual = 1.0 / np.median(np.diff(time_resampled))
    return time_resampled, signal_resampled, fs_actual

def align_to_reference(signal, reference_signal, ct_timing_ms, fs=128.0):
    """Align signal to reference using CT timing."""
    signal = np.asarray(signal, dtype=float)
    reference_signal = np.asarray(reference_signal, dtype=float)
    
    idx_ct = int(round((ct_timing_ms / 1000.0) * fs))
    idx_peak = np.argmax(reference_signal)
    shift = idx_peak - idx_ct
    
    dt = 1.0 / fs
    original_len = len(signal)
    
    if shift > 0:
        pad_before = shift
        pad_after = 0
    else:
        pad_before = 0
        pad_after = abs(shift)
    
    extended_signal = np.pad(signal, (pad_before, pad_after), mode='constant', constant_values=np.nan)
    extended_len = len(extended_signal)
    extended_time = np.arange(extended_len) * dt - (pad_before * dt)
    
    aligned_signal = np.roll(extended_signal, shift)
    
    return aligned_signal, extended_time