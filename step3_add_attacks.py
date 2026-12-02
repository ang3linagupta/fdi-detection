import numpy as np
import pandas as pd

np.random.seed(42)

# Load the normal data we made in step 2
df_normal = pd.read_csv("normal_data.csv")

def make_attack(row, attack_type):
    row = row.copy()

    if attack_type == "T1":  # Line Rating FDI - sudden fake drop in line rating
        row["line_rating_factor"] = row["line_rating_factor"] * 0.5

    elif attack_type == "T2":  # Coordinated Bid FDI - inflate cheapest bid
        row["bid_min"] = row["bid_min"] * 3.0

    elif attack_type == "T3":  # Topology FDI - falsely report line as tripped
        row["line_rating_factor"] = 0.01

    elif attack_type == "T4":  # Load/Gen FDI - the SNEAKY one
        row["load_base"] = row["load_base"] * 1.15
        row["bid_max"] = row["bid_max"] * 0.9

    elif attack_type == "T5":  # Multi-Vector - combine T1 + T4
        row["line_rating_factor"] = row["line_rating_factor"] * 0.5
        row["load_base"] = row["load_base"] * 1.15
        row["bid_max"] = row["bid_max"] * 0.9

    row["label"] = attack_type
    return row

# How many of each attack type to create
attack_counts = {
    "T1": 800,
    "T2": 1300,
    "T3": 1900,
    "T4": 260,
    "T5": 1100
}

attack_rows = []

for attack_type, n in attack_counts.items():
    # randomly pick n normal rows to turn into attacks
    sample_idx = np.random.choice(df_normal.index, size=n, replace=False)
    for idx in sample_idx:
        attacked_row = make_attack(df_normal.loc[idx], attack_type)
        attack_rows.append(attacked_row)

df_attacks = pd.DataFrame(attack_rows)

# Combine normal + attacks into one big table, then sort by time
df_full = pd.concat([df_normal, df_attacks], ignore_index=True)
df_full["timestamp"] = pd.to_datetime(df_full["timestamp"])
df_full = df_full.sort_values("timestamp").reset_index(drop=True)

# Save it
df_full.to_csv("full_data.csv", index=False)

print("Done! Label counts:")
print(df_full["label"].value_counts())

print("\nTotal rows:", len(df_full))