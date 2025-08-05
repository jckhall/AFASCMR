from config.paths import path_manager
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.metadata import get_params
from src.processing import resample_signal, align_to_reference
from src.analysis import compute_gradient
from src.visualization import plot_signals_with_gradients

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

if __name__ == "__main__":
    participant_id = 'AFAS01'
    
    # Load participant parameters and data
    params = get_params(participant_id, DEFAULT_PARAMS)
    df = load_waveforms(participant_id)
    
    t1_time_s = df[TIME_T2_COL].dropna() / 1000.0  # convert ms to seconds
    t1_flow = df[FLOW_T2_COL].dropna()
    t1_pressure = df[PRESSURE_T2_COL].dropna()
    
    # Create 128Hz time array for pressure starting at zero (in seconds)
    dt_128hz_s = 1.0 / 128.0  # seconds per sample at 128 Hz
    pressure_time_s = np.arange(len(t1_pressure)) * dt_128hz_s
    
    # Upsample flow to 128Hz
    flow_time_resampled_s, flow_resampled, fs_actual = resample_signal(t1_time_s, t1_flow, target_fs=128.0)
    
    # Align flow to CT timing (keep pressure stationary)
    ct_timing_s = params['CT_1_T1'] / 1000.0
    flow_peak_idx = np.argmax(flow_resampled)
    flow_peak_time = flow_time_resampled_s[flow_peak_idx]
    
    # Calculate time shift needed to move flow peak to CT timing
    time_shift = ct_timing_s - flow_peak_time
    flow_time_aligned = flow_time_resampled_s + time_shift
    
    # Use pressure's original 128Hz timeline as reference
    time_common_s = pressure_time_s
    pressure_common = t1_pressure
    
    # Interpolate flow onto pressure's timeline  
    from scipy.interpolate import interp1d
    flow_interp = interp1d(flow_time_aligned, flow_resampled, bounds_error=False, fill_value=np.nan)
    flow_common = flow_interp(time_common_s)
    
    # Calculate flow gradient (foot to 95% time-to-peak)
    flow_grad_results = compute_gradient(flow_common, time_common_s)
    flow_grad, flow_foot_time, flow_end_time, flow_foot_val, flow_end_val = flow_grad_results
    
    # Calculate pressure gradient using the same time points as flow
    foot_idx = np.argmin(np.abs(time_common_s - flow_foot_time))
    end_idx = np.argmin(np.abs(time_common_s - flow_end_time))
    
    pressure_foot_val = pressure_common[foot_idx]
    pressure_end_val = pressure_common[end_idx]
    pressure_grad = (pressure_end_val - pressure_foot_val) / (flow_end_time - flow_foot_time)
    
    print(f"Flow gradient: {flow_grad:.2f}, Pressure gradient: {pressure_grad:.2f}")
    
    # Create dataframe of processed signals
    signals_df = pd.DataFrame({
        'time_s': time_common_s,
        'flow': flow_common,
        'pressure': pressure_common
    })
    
    print(f"\nProcessed signals DataFrame:")
    # print(display(signals_df))
    print(f"Shape: {signals_df.shape}")
    
    # Plot with gradient lines
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    # Plot flow
    ax1.plot(time_common_s, flow_common, color='tab:blue', lw=2.5, label='Flow')
    ax1.plot([flow_foot_time, flow_end_time], [flow_foot_val, flow_end_val], 
             color='black', ls='--', lw=3, alpha=0.7, label='Flow gradient')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Flow')
    ax1.set_ylim(bottom=0)
    
    # Plot pressure on twin axis
    ax2 = ax1.twinx()
    ax2.plot(time_common_s, pressure_common, color='tab:red', ls='--', lw=2, label='Pressure')
    ax2.plot([flow_foot_time, flow_end_time], [pressure_foot_val, pressure_end_val], 
             color='black', ls=':', lw=3, alpha=0.7, label='Pressure gradient')
    ax2.set_ylabel('Pressure')
    ax2.set_ylim(bottom=0)
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()

    plt.show()
    