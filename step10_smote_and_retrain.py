import numpy as np
import joblib
from imblearn.over_sampling import SMOTE
from collections import Counter
from xgboost import XGBClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input

# Load original train/test data
X_train = np.load("X_train.npy")   # shape (samples, 6, 9)
X_test = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")

le = joblib.load("label_encoder.pkl")
n_classes = len(le.classes_)

print("BEFORE SMOTE - training class counts:")
print(Counter(y_train))

# --- SMOTE needs flat (2D) data, but our X_train is 3D (samples, 6, 9) ---
# So we temporarily "flatten" each 6-hour window into one long row of 54 numbers,
# balance it, then reshape it back into (6, 9) afterward.
n_samples, window_size, n_features = X_train.shape
X_train_flat_for_smote = X_train.reshape(n_samples, window_size * n_features)

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_balanced_flat, y_train_balanced = smote.fit_resample(X_train_flat_for_smote, y_train)

print("\nAFTER SMOTE - training class counts:")
print(Counter(y_train_balanced))

# Reshape back into sequences (needed for the LSTM)
X_train_balanced_seq = X_train_balanced_flat.reshape(-1, window_size, n_features)

# Save the balanced data so we can reuse it
np.save("X_train_balanced_seq.npy", X_train_balanced_seq)
np.save("X_train_balanced_flat.npy", X_train_balanced_flat)
np.save("y_train_balanced.npy", y_train_balanced)

print("\nBalanced sequence shape:", X_train_balanced_seq.shape)

# ============================================
# RETRAIN XGBOOST on balanced data
# ============================================
print("\n--- Retraining XGBoost on balanced data ---")
X_test_flat = X_test[:, -1, :]
X_train_balanced_flat_lasthour = X_train_balanced_seq[:, -1, :]

xgb_model = XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    random_state=42, eval_metric="mlogloss"
)
xgb_model.fit(X_train_balanced_flat_lasthour, y_train_balanced)
joblib.dump(xgb_model, "xgboost_model_balanced.pkl")

test_acc = xgb_model.score(X_test_flat, y_test)
print(f"XGBoost test accuracy (balanced): {test_acc:.4f}")

# ============================================
# RETRAIN LSTM on balanced data
# ============================================
print("\n--- Retraining LSTM on balanced data ---")
model = Sequential([
    Input(shape=(window_size, n_features)),
    LSTM(64, return_sequences=False),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dense(n_classes, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

model.fit(
    X_train_balanced_seq, y_train_balanced,
    epochs=20, batch_size=32, validation_split=0.1, verbose=1
)
model.save("lstm_model_balanced.keras")

print("\nDone! Balanced models saved.")