import pandas as pd
import numpy as np

def compute_vibration_score(csv_path):

    
    data = pd.read_csv(csv_path)

    
    data["vibration"] = np.sqrt(
        data["accel_x"]**2 +
        data["accel_y"]**2 +
        data["accel_z"]**2
    )

    
    roughness = data["vibration"].std()

    
    vibration_score = min(1, roughness / 5)

    return vibration_score
