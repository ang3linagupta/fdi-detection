import numpy as np
import joblib
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input

# Load our train/test data from the last step
X_train = np.load("X_train.npy")
X_test = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")

le = joblib.load("label_encoder.pkl")
n_classes = len(le.classes_)

window_size = X_train.shape[1]     # 6
n_features = X_train.shape[2]      # 9

print("Building LSTM model...")
print("Window size:", window_size, "| Features per hour:", n_features, "| Classes:", n_classes)

# --- Build the model, layer by layer ---
model = Sequential([
    Input(shape=(window_size, n_features)),   # tells the model the shape of one input example
    LSTM(64, return_sequences=False),          # the "memory" layer - reads the 6-hour sequence
    Dropout(0.3),                              # randomly ignores 30% of connections during training (prevents overfitting)
    Dense(32, activation="relu"),              # a normal "thinking" layer
    Dense(n_classes, activation="softmax")     # output layer - gives a probability for each of the 6 classes
])

# Set up HOW the model will learn
model.compile(
    optimizer="adam",                          # the learning algorithm
    loss="sparse_categorical_crossentropy",    # how we measure "wrongness" for multi-class problems
    metrics=["accuracy"]
)

model.summary()

# --- Train the model ---
print("\nTraining now... this may take a few minutes.")
history = model.fit(
    X_train, y_train,
    epochs=20,              # go through the whole training set 20 times
    batch_size=32,          # look at 32 examples at a time before updating
    validation_split=0.1,   # secretly hold out 10% of training data to check progress each epoch
    verbose=1
)

# Save the trained model so we don't have to retrain every time
model.save("lstm_model.keras")

print("\nDone! Model saved as lstm_model.keras")