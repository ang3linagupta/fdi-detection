import numpy as np
import joblib
from collections import Counter

y_pred_xgb = np.load("y_pred_xgb.npy")
y_pred_lstm = np.load("y_pred_lstm.npy")
y_test = np.load("y_test.npy")
le = joblib.load("label_encoder.pkl")

print("What XGBoost predicted (balanced model):")
print(Counter(y_pred_xgb))

print("\nWhat LSTM predicted (balanced model):")
print(Counter(y_pred_lstm))

print("\nActual true labels in test set:")
print(Counter(y_test))

print("\nClass mapping:")
for i, name in enumerate(le.classes_):
    print(f"  {i} = {name}")