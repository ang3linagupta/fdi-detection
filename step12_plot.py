import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import recall_score

y_test = np.load("y_test.npy")
y_pred_xgb = np.load("y_pred_xgb.npy")
y_pred_lstm = np.load("y_pred_lstm.npy")
le = joblib.load("label_encoder.pkl")
class_names = list(le.classes_)

# Get per-class recall (detection rate) for both models
recall_xgb = recall_score(y_test, y_pred_xgb, average=None, labels=range(len(class_names)))
recall_lstm = recall_score(y_test, y_pred_lstm, average=None, labels=range(len(class_names)))

# Convert to percentages
recall_xgb_pct = recall_xgb * 100
recall_lstm_pct = recall_lstm * 100

# --- Plot ---
x = np.arange(len(class_names))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
bars1 = ax.bar(x - width/2, recall_xgb_pct, width, label="XGBoost (snapshot only)", color="#4C72B0")
bars2 = ax.bar(x + width/2, recall_lstm_pct, width, label="LSTM (6-hour memory)", color="#DD8452")

ax.set_ylabel("Detection Rate (%)")
ax.set_title("Detection Rate per Attack Type: XGBoost vs LSTM")
ax.set_xticks(x)
ax.set_xticklabels(class_names)
ax.set_ylim(0, 105)
ax.axhline(90, color="gray", linestyle="--", linewidth=1, label="90% reference")
ax.legend()

# Add value labels on top of bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height:.1f}%",
                    xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8)

plt.tight_layout()
plt.savefig("detection_comparison.png", dpi=150)
print("Saved chart as detection_comparison.png")
plt.show()