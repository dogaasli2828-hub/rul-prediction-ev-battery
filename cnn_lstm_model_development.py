# ==========================================================
# 5.4 CNN-LSTM MODEL DEVELOPMENT
# ==========================================================
# Girdi : results/baseline_windows.npz (5.2), y_scaler.pkl
# Cikti : results/cnn_lstm_baseline.keras, metrikler, grafikler
# ==========================================================

import os
import json
import numpy as np
import matplotlib.pyplot as plt

from models import (RESULT_FOLDER, set_seed, load_hparams, build_model,
                    fit_model, evaluate, load_baseline_windows, load_y_scaler)

SEED = 42
set_seed(SEED)

hp = load_hparams("cnn_lstm")
print("Hiperparametreler:", hp)

data = load_baseline_windows(hp["window"])
y_scaler = load_y_scaler()

X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]

y_train_s = y_scaler.transform(y_train.reshape(-1, 1))
y_val_s = y_scaler.transform(y_val.reshape(-1, 1))
print(f"Egitim: {X_train.shape}  Dogrulama: {X_val.shape}  Test: {X_test.shape}")

# ---------------- MODEL ----------------
model = build_model("cnn_lstm", X_train.shape[1], X_train.shape[2], hp)
model.summary()

# ---------------- EGITIM ----------------
history, seconds = fit_model(model, X_train, y_train_s, X_val, y_val_s,
                             batch_size=hp["batch_size"], verbose=1)
model.save(os.path.join(RESULT_FOLDER, "cnn_lstm_baseline.keras"))

# ---------------- DEGERLENDIRME ----------------
pred_val, m_val = evaluate(model, X_val, y_val, y_scaler)
pred_test, m_test = evaluate(model, X_test, y_test, y_scaler)
print("\nDogrulama :", {k: round(v, 3) for k, v in m_val.items()})
print("Test      :", {k: round(v, 3) for k, v in m_test.items()})

results = {
    "model": "CNN-LSTM",
    "hyperparameters": hp,
    "n_parameters": int(model.count_params()),
    "epochs_run": len(history.history["loss"]),
    "training_seconds": round(seconds, 1),
    "best_val_loss": float(min(history.history["val_loss"])),
    "validation": m_val,
    "test": m_test,
}
with open(os.path.join(RESULT_FOLDER, "cnn_lstm_baseline_metrics.json"), "w") as f:
    json.dump(results, f, indent=2)

np.savez(os.path.join(RESULT_FOLDER, "cnn_lstm_baseline_predictions.npz"),
         y_true=y_test, y_pred=pred_test, ids=data["ids_test"])

# LSTM sonucu varsa karsilastir
lstm_path = os.path.join(RESULT_FOLDER, "lstm_baseline_metrics.json")
if os.path.exists(lstm_path):
    with open(lstm_path) as f:
        lstm_test = json.load(f)["test"]
    print("\nTest karsilastirmasi (LSTM vs CNN-LSTM):")
    for k in ("MAE", "RMSE", "MAPE", "R2"):
        print(f"  {k:5s}: {lstm_test[k]:10.3f}  |  {m_test[k]:10.3f}")

# ---------------- GRAFIKLER ----------------
plt.figure(figsize=(7, 4.5))
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("MSE (scaled)")
plt.title("CNN-LSTM training history")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULT_FOLDER, "cnn_lstm_training_history.png"), dpi=300)
plt.close()

plt.figure(figsize=(5.5, 5.5))
plt.scatter(y_test, pred_test, s=6, alpha=0.4)
lim = [0, max(y_test.max(), pred_test.max()) * 1.05]
plt.plot(lim, lim, "r--", label="Ideal")
plt.xlabel("Actual RUL (cycles)")
plt.ylabel("Predicted RUL (cycles)")
plt.title("CNN-LSTM: predicted vs. actual RUL (test)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULT_FOLDER, "cnn_lstm_pred_vs_actual.png"), dpi=300)
plt.close()

print("\nCNN-LSTM model training completed.")
