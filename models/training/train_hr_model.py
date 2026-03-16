import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Load the CSV you generated earlier
df = pd.read_csv('datasets/hr_synthetic/hr_stress_dataset.csv')
X = df[['hr_mean', 'hr_trend']]
y = df['label']

# Scale features for better accuracy
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train the Random Forest
model = RandomForestClassifier(n_estimators=100)
model.fit(X_scaled, y)

# Save both the model and the scaler
joblib.dump(model, '../trained/hr_stress_model.pkl')
joblib.dump(scaler, '../trained/hr_scaler.pkl')
print("✅ Heart Rate Model and Scaler saved!")