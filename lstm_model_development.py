# ==========================================================
# 5.3 LSTM MODEL DEVELOPMENT
# ==========================================================
# Girdi : 5.2'de uretilen results/baseline_windows.npz ve y_scaler.pkl
# Cikti : results/lstm_baseline.keras, metrikler, grafikler
# ==========================================================

import os
import json
import numpy as np
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------- AYARLAR ----------------
RESULT_FOLDER = "results"
SEED = 42

LSTM_UNITS_1 = 64
LSTM_UNITS_2 = 32
DENSE_UNITS = 16
DROPOUT = 0.2
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 200
ES_PATIENCE = 20            # EarlyStopping
LR_PATIENCE = 8             # ReduceLROnPlateau

np.random.seed(SEED)
tf.random.set_seed(SEED)
os.makedirs(RESULT_FOLDER, exist_ok=True)


# ---------------- VERIYI YUKLE ----------------
data = np.load(os.path.join(RESULT_FOLDER, "baseline_windows.npz"),
               allow_pickle=True)
y_scaler = joblib.load(os.path.join(RESULT_FOLDER, "y_scaler.pkl"))

X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]
ids_test = data["ids_test"]

# Hedef (RUL) olceklenir; metrikler orijinal birimde (cevrim) hesaplanir
y_train_s = y_scaler.transform(y_train.reshape(-1, 1))
y_val_s = y_scaler.transform(y_val.reshape(-1, 1))

n_steps, n_features = X_train.shape[1], X_train.shape[2]
print(f"Egitim: {X_train.shape}  Dogrulama: {X_val.shape}  Test: {X_test.shape}")


# ---------------- MODEL ----------------
def build_lstm_model(n_steps, n_features):
    model = Sequential([
        Input(shape=(n_steps, n_features)),
        LSTM(LSTM_UNITS_1, return_sequences=True),
        Dropout(DROPOUT),
        LSTM(LSTM_UNITS_2),
        Dropout(DROPOUT),
        Dense(DENSE_UNITS, activation="relu"),
        Dense(1, activation="linear"),
    ])
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss="mse", metrics=["mae"])
    return model


model = build_lstm_model(n_steps, n_features)
model.summary()

callbacks = [
    EarlyStopping(monitor="val_loss", patience=ES_PATIENCE,
                  restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                      patience=LR_PATIENCE, min_lr=1e-5),
]

# ---------------- EGITIM ----------------
# Pencereler bagimsiz orneklerdir, bu nedenle karistirmak dogrudur.
history = model.fit(
    X_train, y_train_s,
    validation_data=(X_val, y_val_s),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True,
    callbacks=callbacks,
    verbose=1,
)

model.save(os.path.join(RESULT_FOLDER, "lstm_baseline.keras"))


# ---------------- DEGERLENDIRME ----------------
def evaluate(X, y_true):
    pred_s = model.predict(X, verbose=0)
    pred = y_scaler.inverse_transform(pred_s).ravel()
    pred = np.clip(pred, 0, None)               # RUL negatif olamaz
    mask = y_true > 0
    return pred, {
        "MAE": float(mean_absolute_error(y_true, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, pred))),
        "MAPE": float(np.mean(np.abs((y_true[mask] - pred[mask])
                                     / y_true[mask])) * 100),
        "R2": float(r2_score(y_true, pred)),
    }


pred_val, m_val = evaluate(X_val, y_val)
pred_test, m_test = evaluate(X_test, y_test)

print("\nDogrulama :", {k: round(v, 3) for k, v in m_val.items()})
print("Test      :", {k: round(v, 3) for k, v in m_test.items()})

results = {
    "model": "LSTM",
    "n_parameters": int(model.count_params()),
    "epochs_run": len(history.history["loss"]),
    "best_val_loss": float(min(history.history["val_loss"])),
    "validation": m_val,
    "test": m_test,
}
with open(os.path.join(RESULT_FOLDER, "lstm_baseline_metrics.json"), "w") as f:
    json.dump(results, f, indent=2)

np.savez(os.path.join(RESULT_FOLDER, "lstm_baseline_predictions.npz"),
         y_true=y_test, y_pred=pred_test, ids=ids_test)


# ---------------- GRAFIKLER ----------------
# 1) Egitim egrisi
plt.figure(figsize=(7, 4.5))
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("MSE (scaled)")
plt.title("LSTM training history")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULT_FOLDER, "lstm_training_history.png"), dpi=300)
plt.close()

# 2) Gercek - tahmin
plt.figure(figsize=(5.5, 5.5))
plt.scatter(y_test, pred_test, s=6, alpha=0.4)
lim = [0, max(y_test.max(), pred_test.max()) * 1.05]
plt.plot(lim, lim, "r--", label="Ideal")
plt.xlabel("Actual RUL (cycles)")
plt.ylabel("Predicted RUL (cycles)")
plt.title("LSTM: predicted vs. actual RUL (test)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULT_FOLDER, "lstm_pred_vs_actual.png"), dpi=300)
plt.close()

print("\nLSTM model training completed.")
