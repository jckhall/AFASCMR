"""Analysis functions for gradient calculations."""

import numpy as np

def compute_gradient(signal, time, start_threshold=3.0, end_fraction=0.95):
    """Compute gradient from signal foot to 95% time to peak."""
    signal = np.asarray(signal)
    time = np.asarray(time)
    
    peak_idx = np.argmax(signal)
    peak_time = time[peak_idx]
    
    # Find foot (first point above threshold)
    foot_mask = signal > start_threshold
    if foot_mask.any():
        foot_idx = np.argmax(foot_mask)
    else:
        foot_mask = signal != 0
        if foot_mask.any():
            foot_idx = np.argmax(foot_mask)
        else:
            foot_idx = 0
    
    foot_time = time[foot_idx]
    foot_value = signal[foot_idx]
    
    # Calculate end time (95% of time from foot to peak)
    time_to_peak = peak_time - foot_time
    end_time = foot_time + (end_fraction * time_to_peak)
    
    # Find closest time point to end_time
    time_diff = np.abs(time - end_time)
    end_idx = np.argmin(time_diff)
    end_time_actual = time[end_idx]
    end_value = signal[end_idx]
    
    # Calculate gradient
    gradient = (end_value - foot_value) / (end_time_actual - foot_time)
    
    return gradient, foot_time, end_time_actual, foot_value, end_value