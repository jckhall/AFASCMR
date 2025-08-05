from config.paths import path_manager
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np
from src.metadata import get_params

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



if __name__ == "__main__":
    participant_id = 'AFAS01'
    
    # Load participant parameters (use saved metadata or defaults)
    params = get_params(participant_id, DEFAULT_PARAMS)
    print(f"Parameters for {participant_id}: {params}")
    