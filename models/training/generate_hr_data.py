import pandas as pd
import numpy as np
import os

# Create the folder if it doesn't exist
os.makedirs('../../datasets/hr_synthetic/', exist_ok=True)

def create_hr_stress_dataset(n_samples=5000):
    data = []
    for _ in range(n_samples):
        # 40% chance of a "stress/emergency" state
        is_stress = np.random.rand() < 0.4 
        
        if is_stress:
            hr_mean = np.random.normal(105, 10) # High HR
            hr_trend = np.random.uniform(0.5, 2.0) # Rapidly increasing
            label = 1 # Alert
        else:
            hr_mean = np.random.normal(72, 5) # Normal HR
            hr_trend = np.random.uniform(-0.1, 0.1) # Stable
            label = 0 # No Alert
            
        data.append({'hr_mean': hr_mean, 'hr_trend': hr_trend, 'label': label})
    
    return pd.DataFrame(data)

# Generate and save
df = create_hr_stress_dataset()
df.to_csv('../../datasets/hr_synthetic/hr_stress_dataset.csv', index=False)
print("✅ Heart Rate Dataset created in sheshield/datasets/hr_synthetic/")