import numpy as np
import joblib
from xgboost import XGBClassifier

# Load the same train/test data as the LSTM used
X_train = np.load("X_train.npy")
X_test = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")

# XGBoost can't read 3D sequences - it only understands flat rows.
# So we take ONLY the last hour from each 6-hour window (the "current" hour).
# This makes it a fair comparison: same current-hour info, just no memory of the past.
X_train_flat = X_train[:, -1, :]   # shape becomes (samples, 9) instead of (samples, 6, 9)
X_test_flat = X_test[:, -1, :]

print("Flattened training shape:", X_train_flat.shape)

# Build and train the model
xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="mlogloss"
)

print("Training XGBoost...")
xgb_model.fit(X_train_flat, y_train)

# Save it
joblib.dump(xgb_model, "xgboost_model.pkl")

print("Done! Model saved as xgboost_model.pkl")

# Quick accuracy check
train_acc = xgb_model.score(X_train_flat, y_train)
test_acc = xgb_model.score(X_test_flat, y_test)
print(f"\nTraining accuracy: {train_acc:.4f}")
print(f"Test accuracy: {test_acc:.4f}")