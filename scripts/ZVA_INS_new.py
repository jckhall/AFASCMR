from config.paths import path_manager
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.metadata import get_params
from src.processing import resample_signal
from src.analysis import compute_gradient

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
    """Process baseline or post timepoint."""
    from scipy.interpolate import interp1d
    
    # Extract and convert to seconds
    time_s = df[time_col].dropna() / 1000.0
    flow = df[flow_col].dropna()
    pressure = df[pressure_col].dropna()
    
    # Create 128Hz time array for pressure
    dt_128hz_s = 1.0 / 128.0
    pressure_time_s = np.arange(len(pressure)) * dt_128hz_s
    
    # Upsample flow to 128Hz
    flow_time_resampled_s, flow_resampled, _ = resample_signal(time_s, flow, target_fs=128.0)
    
    # Align flow to CT timing
    ct_timing_s = ct_timing_ms / 1000.0
    flow_peak_idx = np.argmax(flow_resampled)
    flow_peak_time = flow_time_resampled_s[flow_peak_idx]
    time_shift = ct_timing_s - flow_peak_time
    flow_time_aligned = flow_time_resampled_s + time_shift
    
    # Interpolate flow onto pressure timeline
    flow_interp = interp1d(flow_time_aligned, flow_resampled, bounds_error=False, fill_value=np.nan)
    flow_aligned = flow_interp(pressure_time_s)
    
    # Simple gradient calculation - find peak and 95% time to peak
    valid_flow = flow_aligned[~np.isnan(flow_aligned)]
    valid_time = pressure_time_s[~np.isnan(flow_aligned)]
    
    if len(valid_flow) > 0:
        # Find peak
        peak_idx = np.argmax(valid_flow)
        peak_time = valid_time[peak_idx]
        peak_val = valid_flow[peak_idx]
        
        # Find foot (threshold = 3.0)
        foot_mask = valid_flow > 3.0
        if foot_mask.any():
            foot_idx = np.argmax(foot_mask)
        else:
            foot_idx = 0
        
        foot_time = valid_time[foot_idx]
        foot_val = valid_flow[foot_idx]
        
        # 95% time to peak
        time_to_peak = peak_time - foot_time
        end_time = foot_time + (0.95 * time_to_peak)
        
        # Find closest time point
        end_idx = np.argmin(np.abs(valid_time - end_time))
        end_time_actual = valid_time[end_idx]
        end_val = valid_flow[end_idx]
        
        flow_grad = (end_val - foot_val) / (end_time_actual - foot_time)
        
        print(f"  Peak: {peak_val:.2f} at {peak_time:.3f}s")
        print(f"  Foot: {foot_val:.2f} at {foot_time:.3f}s") 
        print(f"  95% point: {end_val:.2f} at {end_time_actual:.3f}s")
        
        flow_foot_time, flow_end_time = foot_time, end_time_actual
        flow_foot_val, flow_end_val = foot_val, end_val
    else:
        flow_grad = 0
        flow_foot_time = flow_end_time = 0
        flow_foot_val = flow_end_val = 0
    
    foot_idx = np.argmin(np.abs(pressure_time_s - flow_foot_time))
    end_idx = np.argmin(np.abs(pressure_time_s - flow_end_time))
    pressure_foot_val = pressure[foot_idx]
    pressure_end_val = pressure[end_idx]
    pressure_grad = (pressure_end_val - pressure_foot_val) / (flow_end_time - flow_foot_time)
    
    print(f"  Pressure values: foot={pressure_foot_val:.2f}, end={pressure_end_val:.2f}")
    
    return {
        'time_ms': pressure_time_s * 1000.0,  # convert back to ms for plotting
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
    
    # Load participant parameters and data
    params = get_params(participant_id, DEFAULT_PARAMS)
    df = load_waveforms(participant_id)
    
    # Process baseline (T1) and post (T2)
    print("Processing baseline...")
    baseline = process_timepoint(df, TIME_T1_COL, FLOW_T1_COL, PRESSURE_T1_COL, params['CT_1_T1'])
    print("Processing post...")
    post = process_timepoint(df, TIME_T2_COL, FLOW_T2_COL, PRESSURE_T2_COL, params['CT_1_T2'])
    
    print(f"Baseline - Flow gradient: {baseline['flow_grad']:.2f}, Pressure gradient: {baseline['pressure_grad']:.2f}")
    print(f"Post - Flow gradient: {post['flow_grad']:.2f}, Pressure gradient: {post['pressure_grad']:.2f}")
    
    # Plot like the reference chart
    fig, ax1 = plt.subplots(figsize=(12, 8))
    
    # Debug: Check data ranges
    print(f"Baseline flow range: {np.nanmin(baseline['flow']):.1f} to {np.nanmax(baseline['flow']):.1f}")
    print(f"Post flow range: {np.nanmin(post['flow']):.1f} to {np.nanmax(post['flow']):.1f}")
    print(f"Baseline pressure range: {np.nanmin(baseline['pressure']):.1f} to {np.nanmax(baseline['pressure']):.1f}")
    print(f"Post pressure range: {np.nanmin(post['pressure']):.1f} to {np.nanmax(post['pressure']):.1f}")
    
    # Flow on left axis
    ax1.plot(baseline['time_ms'], baseline['flow'], 'k--', lw=2, label='AA flow')
    ax1.plot(post['time_ms'], post['flow'], 'b-', lw=2, label='flow post TAVI')
    
    # Add flow gradient lines
    print(f"Baseline gradient: {baseline['grad_times_ms']} -> {baseline['grad_flow_vals']}")
    print(f"Post gradient: {post['grad_times_ms']} -> {post['grad_flow_vals']}")
    
    ax1.plot(baseline['grad_times_ms'], baseline['grad_flow_vals'], 'k-', lw=4, alpha=0.9, label='baseline flow gradient')
    ax1.plot(post['grad_times_ms'], post['grad_flow_vals'], 'b-', lw=4, alpha=0.9, label='post flow gradient')
    
    ax1.set_xlabel('time (msec)')
    ax1.set_ylabel('Flow (mL/s)', color='k')
    ax1.set_ylim(bottom=-10, top=400)
    
    # Pressure on right axis
    ax2 = ax1.twinx()
    ax2.plot(baseline['time_ms'], baseline['pressure'], 'k-', lw=2, label='Aortic pressure')
    ax2.plot(post['time_ms'], post['pressure'], color='orange', linestyle='-', lw=2, label='pressure post TAVI')
    
    # Add pressure gradient lines
    ax2.plot(baseline['grad_times_ms'], baseline['grad_pressure_vals'], 'k--', lw=3, alpha=0.8, label='baseline pressure gradient')
    ax2.plot(post['grad_times_ms'], post['grad_pressure_vals'], color='orange', linestyle='--', lw=3, alpha=0.8, label='post pressure gradient')
    
    ax2.set_ylabel('Pressure (mmHg)', color='k')
    ax2.set_ylim(bottom=0, top=180)
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    plt.show()