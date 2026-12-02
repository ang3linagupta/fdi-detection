import numpy as np
import joblib
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

# Load test data (same for both models - fair comparison)
X_test = np.load("X_test.npy")          # shape (samples, 6, 9) - for LSTM
y_test = np.load("y_test.npy")

X_test_flat = X_test[:, -1, :]           # shape (samples, 9) - snapshot only, for XGBoost

le = joblib.load("label_encoder.pkl")
class_names = le.classes_

# --- Load both balanced models ---
xgb_model = joblib.load("xgboost_model_balanced.pkl")
lstm_model = load_model("lstm_model_balanced.keras")

# --- Get predictions from each ---
y_pred_xgb = xgb_model.predict(X_test_flat)

y_pred_lstm_probs = lstm_model.predict(X_test)
y_pred_lstm = np.argmax(y_pred_lstm_probs, axis=1)   # pick the class with highest probability

# --- Print full reports ---
print("=" * 60)
print("XGBOOST (snapshot only - no memory)")
print("=" * 60)
print(classification_report(y_test, y_pred_xgb, target_names=class_names, digits=3))

print("\n" + "=" * 60)
print("LSTM (6-hour memory)")
print("=" * 60)
print(classification_report(y_test, y_pred_lstm, target_names=class_names, digits=3))

# --- Specifically zoom in on T4 (the sneaky attack) ---
def get_recall_for_class(y_true, y_pred, class_name, class_names):
    class_idx = list(class_names).index(class_name)
    mask = (y_true == class_idx)
    if mask.sum() == 0:
        return None
    correct = (y_pred[mask] == class_idx).sum()
    total = mask.sum()
    return correct / total

print("\n" + "=" * 60)
print("HEADLINE RESULT: T4 (Load/Gen FDI) detection rate")
print("=" * 60)
t4_xgb = get_recall_for_class(y_test, y_pred_xgb, "T4", class_names)
t4_lstm = get_recall_for_class(y_test, y_pred_lstm, "T4", class_names)
print(f"XGBoost (no memory):  {t4_xgb*100:.1f}%")
print(f"LSTM (with memory):   {t4_lstm*100:.1f}%")

if t4_lstm > t4_xgb:
    print(f"\n>>> LSTM improved T4 detection by {(t4_lstm-t4_xgb)*100:.1f} percentage points!")
else:
    print(f"\n>>> LSTM did NOT improve T4 detection in this run.")

# Save predictions for plotting later
np.save("y_pred_xgb.npy", y_pred_xgb)
np.save("y_pred_lstm.npy", y_pred_lstm)

print("\nDone! Saved predictions for visualization step.")