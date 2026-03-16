import pandas as pd
import numpy as np
import os

# 1. CREATE ALL DIRECTORIES FIRST
folders = [
    'datasets/TESS',
    'datasets/hr_synthetic',
    'models/trained',
    'firmware'
]

for folder in folders:
    if not os.path.exists(folder):
        os.makedirs(folder)
        print(f"Created folder: {folder}")

# 2. GENERATE THE HEART RATE DATA
def create_hr_stress_dataset(n_samples=5000):
    data = []
    for _ in range(n_samples):
        is_stress = np.random.rand() < 0.4 
        if is_stress:
            hr_mean = np.random.normal(105, 10) # High HR (Stress)
            hr_trend = np.random.uniform(0.5, 2.0) # Increasing
            label = 1 
        else:
            hr_mean = np.random.normal(72, 5) # Normal HR
            hr_trend = np.random.uniform(-0.1, 0.1) # Stable
            label = 0
        data.append({'hr_mean': hr_mean, 'hr_trend': hr_trend, 'label': label})
    return pd.DataFrame(data)

# Save it
df = create_hr_stress_dataset()
df.to_csv('datasets/hr_synthetic/hr_stress_dataset.csv', index=False)
print("✅ SUCCESS: datasets/hr_synthetic/hr_stress_dataset.csv created!")