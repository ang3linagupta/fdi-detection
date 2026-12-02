import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

# Load the sequence arrays we made in the last step
X_seq = np.load("X_seq.npy")
y_seq = np.load("y_seq.npy", allow_pickle=True)

# Turn text labels ("Normal","T1","T2"...) into numbers (0,1,2...)
# Models can only work with numbers, not text
le = LabelEncoder()
y_encoded = le.fit_transform(y_seq)

# Save the label encoder so we can convert numbers back to text later
joblib.dump(le, "label_encoder.pkl")

print("Label mapping (text -> number):")
for i, class_name in enumerate(le.classes_):
    print(f"  {class_name} -> {i}")

# Split into 80% training data, 20% test data
# "stratify" makes sure each split has the same % of each attack type
X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_encoded,
    test_size=0.2,
    stratify=y_encoded,
    random_state=42
)

print("\nTraining set shape:", X_train.shape)
print("Test set shape:", X_test.shape)

# Save everything for the next steps
np.save("X_train.npy", X_train)
np.save("X_test.npy", X_test)
np.save("y_train.npy", y_train)
np.save("y_test.npy", y_test)

print("\nDone! Saved train/test splits.")