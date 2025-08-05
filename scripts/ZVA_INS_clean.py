from config.paths import path_manager
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.metadata import get_params
from src.processing import resample_signal
from scipy.interpolate import interp1d

DEFAULT_PARAMS = {
    'CT_1_T1': 109.0,  # ms
    'CT_1_T2': 108.3,  # ms  
}

# Column name constants
TIME_T1_COL = 'TIME_AA_FLOW_T1'
FLOW_T1_COL = 'AA_FLOW_T1'
PRESSURE_T1_COL = 'PRESSURE_T1'
TIME_T2_COL = 'TIME_AA_FLOW_T2'
FLOW_T2_COL = 'AA_FLOW_T2'
PRESSURE_T2_COL = 'PRESSURE_T2'

def load_waveforms(participant_id: str) -> pd.DataFrame:
    """Load waveform data for a participant."""
    waveform_path = path_manager.participant_data_dir / participant_id / 'waveforms.csv'
    return pd.read_csv(waveform_path)

def process_timepoint(df, time_col, flow_col, pressure_col, ct_timing_ms):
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
    foot_idx = np.argmin(flow_aligned[:peak_idx])
    foot_time = pressure_time_s[foot_idx]
    foot_val = flow_aligned[foot_idx]
    
    # Calculate 95% time to peak
    time_to_peak = peak_time - foot_time
    end_time = foot_time + (0.95 * time_to_peak)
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

if __name__ == "__main__":
    participant_id = 'AFAS01'
    
    # Load data and parameters
    params = get_params(participant_id, DEFAULT_PARAMS)
    df = load_waveforms(participant_id)
    
    # Process both timepoints
    baseline = process_timepoint(df, TIME_T1_COL, FLOW_T1_COL, PRESSURE_T1_COL, params['CT_1_T1'])
    post = process_timepoint(df, TIME_T2_COL, FLOW_T2_COL, PRESSURE_T2_COL, params['CT_1_T2'])
    
    print(f"Baseline - Flow gradient: {baseline['flow_grad']:.2f}, Pressure gradient: {baseline['pressure_grad']:.2f}")
    print(f"Post - Flow gradient: {post['flow_grad']:.2f}, Pressure gradient: {post['pressure_grad']:.2f}")
    
    # Create plot matching reference chart style
    fig, ax1 = plt.subplots(figsize=(12, 8))
    
    # Flow curves (left axis)
    ax1.plot(baseline['time_ms'], baseline['flow'], color='tab:red', linestyle='-', lw=2, label='Baseline AA flow')
    ax1.plot(post['time_ms'], post['flow'], color='tab:blue', linestyle='-', lw=2, label='flow post TAVI')
    ax1.plot(baseline['grad_times_ms'], baseline['grad_flow_vals'], 'k--', lw=2, alpha=1.0, label='baseline flow gradient')
    ax1.plot(post['grad_times_ms'], post['grad_flow_vals'], 'k--', lw=2, alpha=1.0, label='post flow gradient')
    ax1.set_xlabel('time (msec)')
    ax1.set_ylabel('Flow (mL/s)', color='k')
    ax1.set_ylim(bottom=-10, top=400)
    
    # Pressure curves (right axis)
    ax2 = ax1.twinx()
    ax2.plot(baseline['time_ms'], baseline['pressure'], color='tab:red', linestyle='--', lw=2, label='Aortic pressure')
    ax2.plot(post['time_ms'], post['pressure'], color='tab:blue', linestyle='--', lw=2, label='pressure post TAVI')
    ax2.plot(baseline['grad_times_ms'], baseline['grad_pressure_vals'], 'k--', lw=2, alpha=1.0, label='baseline pressure gradient')
    ax2.plot(post['grad_times_ms'], post['grad_pressure_vals'], 'k--', lw=2, alpha=1.0, label='post pressure gradient')
    ax2.set_ylabel('Pressure (mmHg)', color='k')
    ax2.set_ylim(bottom=0, top=180)
    
    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    plt.show()