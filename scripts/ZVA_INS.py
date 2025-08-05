from config.paths import path_manager
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np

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

def calculate_gradient(data: pd.Series) -> np.ndarray:
    """Calculate gradient of a data series."""
    return np.gradient(data.values)

def plot_waveforms(df: pd.DataFrame, participant_id: str = None):
    """Plot time series data."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    ax1.plot(df[TIME_T1_COL], df[FLOW_T1_COL], label='Flow T1', alpha=0.7)
    ax1.plot(df[TIME_T2_COL], df[FLOW_T2_COL], label='Flow T2', alpha=0.7)
    ax1.set_ylabel('Flow')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(df[TIME_T1_COL], df[PRESSURE_T1_COL], label='Pressure T1', color='red', alpha=0.7)
    ax2.plot(df[TIME_T2_COL], df[PRESSURE_T2_COL], label='Pressure T2', color='orange', alpha=0.7)
    ax2.set_xlabel('Time')
    ax2.set_ylabel('Pressure')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    if participant_id:
        plt.suptitle(f'Waveforms - {participant_id}')
    plt.tight_layout()
    return fig



if __name__ == "__main__":
    participant_id = 'AFAS01'
    df = load_waveforms(participant_id)
    
    print(f"Data shape: {df.shape}")
    print(f"Flow T1 range: {df[FLOW_T1_COL].min():.2f} to {df[FLOW_T1_COL].max():.2f}")
    
    fig = plot_waveforms(df, participant_id)
    plt.show()
