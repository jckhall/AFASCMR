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

def process_timepoint(df, time_col, flow_col, pressure_col, ct_timing_ms, percent_to_peak=0.95):
    """Process baseline or post timepoint: resample, align, calculate gradients."""
    
    # Step 1: Extract raw data and convert time to seconds
    time_s = df[time_col].dropna() / 1000.0
    flow = df[flow_col].dropna()
    pressure = df[pressure_col].dropna()
    
    # Step 2: Create 128Hz time array for pressure (pressure stays stationary)
    dt_128hz_s = 1.0 / 128.0
    pressure_time_s = np.arange(len(pressure)) * dt_128hz_s
    
    # Step 3: Upsample flow to 128Hz
    flow_time_resampled_s, flow_resampled, _ = resample_signal(time_s, flow, target_fs=128.0)
    
    # Step 4: Align flow peak to CT timing
    ct_timing_s = ct_timing_ms / 1000.0
    flow_peak_idx = np.argmax(flow_resampled)
    flow_peak_time = flow_time_resampled_s[flow_peak_idx]
    time_shift = ct_timing_s - flow_peak_time
    flow_time_aligned = flow_time_resampled_s + time_shift
    
    # Step 5: Interpolate flow onto pressure's 128Hz timeline
    flow_interp = interp1d(flow_time_aligned, flow_resampled, bounds_error=False, fill_value=np.nan)
    flow_aligned = flow_interp(pressure_time_s)
    
    # Step 6: Calculate flow gradient (foot to 95% time-to-peak)
    # Find peak
    peak_idx = np.nanargmax(flow_aligned)
    peak_time = pressure_time_s[peak_idx]
    
    # Find foot (minimum before peak)
    foot_idx = np.nanargmin(flow_aligned[:peak_idx])
    foot_time = pressure_time_s[foot_idx]
    foot_val = flow_aligned[foot_idx]
    
    # Calculate 95% time to peak
    time_to_peak = peak_time - foot_time
    end_time = foot_time + (percent_to_peak * time_to_peak)
    end_idx = np.argmin(np.abs(pressure_time_s - end_time))
    end_time_actual = pressure_time_s[end_idx]
    end_val = flow_aligned[end_idx]
    
    flow_grad = (end_val - foot_val) / (end_time_actual - foot_time)
    flow_foot_time, flow_end_time = foot_time, end_time_actual
    flow_foot_val, flow_end_val = foot_val, end_val

    # Step 7: Calculate pressure gradient using same time points as flow
    foot_idx = np.argmin(np.abs(pressure_time_s - flow_foot_time))
    end_idx = np.argmin(np.abs(pressure_time_s - flow_end_time))
    pressure_foot_val = pressure[foot_idx]
    pressure_end_val = pressure[end_idx]
    pressure_grad = (pressure_end_val - pressure_foot_val) / (flow_end_time - flow_foot_time)
    
    return {
        'time_ms': pressure_time_s * 1000.0,
        'flow': flow_aligned,
        'pressure': pressure,
        'flow_grad': flow_grad,
        'pressure_grad': pressure_grad,
        'grad_times_ms': (flow_foot_time * 1000.0, flow_end_time * 1000.0),
        'grad_flow_vals': (flow_foot_val, flow_end_val),
        'grad_pressure_vals': (pressure_foot_val, pressure_end_val)
    }