import numpy as np
import joblib
from collections import Counter

y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")
le = joblib.load("label_encoder.pkl")

print("Class distribution in TRAINING set:")
counts = Counter(y_train)
for class_num, count in sorted(counts.items()):
    class_name = le.classes_[class_num]
    pct = count / len(y_train) * 100
    print(f"  {class_name}: {count} ({pct:.1f}%)")

# Check XGBoost's actual predictions
xgb_model = joblib.load("xgboost_model.pkl")
X_test = np.load("X_test.npy")
X_test_flat = X_test[:, -1, :]
preds = xgb_model.predict(X_test_flat)

print("\nWhat XGBoost actually predicted on test set:")
pred_counts = Counter(preds)
for class_num, count in sorted(pred_counts.items()):
    class_name = le.classes_[class_num]
    print(f"  {class_name}: {count}")