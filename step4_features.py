import pandas as pd

# Load the full dataset with attacks included
df = pd.read_csv("full_data.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])

# --- Feature 1: Supply spread ---
# Ratio of highest bid to lowest bid. Attacks like T2 inflate this a lot.
df["supply_spread"] = df["bid_max"] / df["bid_min"]

# --- Feature 2: Near-zero rating flag ---
# 1 if the line rating dropped almost to zero (looks "tripped"), else 0
df["near_zero_rating"] = (df["line_rating_factor"] < 0.1).astype(int)

# --- Feature 3: fTAS (Topology Attack Signal) ---
# This is 1 ONLY when a line looks tripped AND it's outside business hours.
# Planned maintenance only happens IN business hours, so this catches
# suspicious topology changes that maintenance could never explain.
df["fTAS"] = df["near_zero_rating"] * (1 - df["is_business_hours"])

# --- Feature 4 & 5: Time features ---
df["hour"] = df["timestamp"].dt.hour
df["dayofweek"] = df["timestamp"].dt.dayofweek

# --- Feature 6: Load-price interaction ---
# Combines load and bid price - helps catch T4 attacks where both shift slightly
df["load_price_interaction"] = df["load_base"] * df["bid_max"]

# Save the final feature-ready dataset
df.to_csv("features_data.csv", index=False)

print("Done! Columns now in the dataset:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nCheck fTAS is working - should be non-zero only for topology attacks:")
print(df.groupby("label")["fTAS"].mean())