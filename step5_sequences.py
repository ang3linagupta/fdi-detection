import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib   # lets us save the scaler for later use

# Load our feature-ready dataset
df = pd.read_csv("features_data.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

# These are the columns the model will actually learn from
feature_cols = [
    "load_base", "bid_min", "bid_max", "supply_spread",
    "line_rating_factor", "fTAS", "hour", "dayofweek",
    "load_price_interaction"
]

# Scale features: makes every column have mean=0, std=1
# This helps neural networks learn much faster and more reliably
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[feature_cols])

# Save the scaler so we can reuse the EXACT same scaling later (important!)
joblib.dump(scaler, "scaler.pkl")

window_size = 6   # look at the last 6 hours to predict the current hour

X_seq = []
y_seq = []

labels = df["label"].values

for i in range(window_size - 1, len(X_scaled)):
    # Grab the 6 hours ending WITH and INCLUDING the current hour i
    window = X_scaled[i - window_size + 1 : i + 1]
    X_seq.append(window)
    y_seq.append(labels[i])   # the label of hour i, which IS the last hour in this window now
X_seq = np.array(X_seq)
y_seq = np.array(y_seq)

print("Shape of X_seq (samples, timesteps, features):", X_seq.shape)
print("Shape of y_seq (samples,):", y_seq.shape)

# Save these arrays to disk so we don't have to redo this every time
np.save("X_seq.npy", X_seq)
np.save("y_seq.npy", y_seq)

print("\nDone! Saved X_seq.npy and y_seq.npy")