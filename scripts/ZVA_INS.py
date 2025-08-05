from config.paths import path_manager
from matplotlib import pyplot as plt
import pandas as pd






if __name__ == "__main__":
    # Load participant data
    participant_data_path = path_manager.participant_data_dir / 'participant_data.csv'
    participant_data = pd.read_csv(participant_data_path)
