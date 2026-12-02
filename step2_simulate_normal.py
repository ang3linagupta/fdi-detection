import numpy as np
import pandas as pd

# Make results repeatable every time we run this
np.random.seed(42)

# Create a list of 17,520 hourly timestamps (2 years)
hours = pd.date_range("2024-01-01", periods=17520, freq="h")

records = []

for t in hours:
    month = t.month
    hour_of_day = t.hour
    is_weekday = t.weekday() < 5          # Monday-Friday = True
    is_business_hours = 9 <= hour_of_day <= 17

    # Lines carry less current in hot summer months (June, July, August)
    derate_factor = 0.85 if month in [6, 7, 8] else 1.0

    # Random planned maintenance, but ONLY allowed on weekday business hours
    maintenance = 1 if (is_weekday and is_business_hours and np.random.rand() < 0.02) else 0

    record = {
        "timestamp": t,
        "load_base": 5 + 2*np.sin(hour_of_day/24*2*np.pi) + np.random.normal(0, 0.3),
        "bid_min": 20 + np.random.normal(0, 2),
        "bid_max": 40 + np.random.normal(0, 3),
        "line_rating_factor": derate_factor,
        "maintenance": maintenance,
        "is_business_hours": int(is_business_hours),
        "label": "Normal"
    }
    records.append(record)

df_normal = pd.DataFrame(records)

# Save it to a file so we don't have to regenerate it every time
df_normal.to_csv("normal_data.csv", index=False)

print("Done! Here are the first 5 rows:")
print(df_normal.head())

print("\nTotal rows created:", len(df_normal))