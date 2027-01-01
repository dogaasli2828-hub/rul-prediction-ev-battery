# ==========================================================
# 5.5 HYPERPARAMETER SELECTION
# ==========================================================
# Her model icin rastgele arama yapilir; secim DOGRULAMA kaybina gore.
# Test verisi bu adimda hic kullanilmaz.
# Cikti: results/hparam_search_<model>.csv ve best_hparams_<model>.json
# (models.load_hparams bu dosyalari otomatik okur)
# ==========================================================

import os
import json
import itertools
import numpy as np
import pandas as pd

from models import (RESULT_FOLDER, DEFAULT_HPARAMS, set_seed, build_model,
                    fit_model, evaluate, load_baseline_windows, load_y_scaler)

N_TRIALS = int(os.environ.get("N_TRIALS", 20))        # model basina deneme
SEARCH_EPOCHS = int(os.environ.get("SEARCH_EPOCHS", 100))
SEARCH_PATIENCE = 10
SEED = 42

SPACE = {
    "lstm": {
        "units1": [32, 64, 128],         # units2 = units1 // 2
        "dropout": [0.1, 0.2, 0.3],
        "lr": [1e-2, 1e-3, 1e-4],
        "batch_size": [16, 32, 64],
        "window": [10, 20, 30],
    },
    "cnn_lstm": {
        "filters": [32, 64, 128],
        "kernel": [3, 5],
        "lstm_units": [32, 64, 128],
        "dropout": [0.1, 0.2, 0.3],
        "lr": [1e-2, 1e-3, 1e-4],
        "batch_size": [16, 32, 64],
        "window": [10, 20, 30],
    },
}

y_scaler = load_y_scaler()
window_cache = {}


def get_data(window):
    if window not in window_cache:
        window_cache[window] = load_baseline_windows(window)
    return window_cache[window]


def make_configs(name, n_trials, rng):
    keys = list(SPACE[name].keys())
    grid = [dict(zip(keys, v)) for v in itertools.product(*SPACE[name].values())]
    rng.shuffle(grid)
    default = {k: DEFAULT_HPARAMS[name][k] for k in keys}
    configs = [default] + [c for c in grid if c != default]
    return configs[:n_trials]


for name in ("lstm", "cnn_lstm"):
    print(f"\n===== {name.upper()} hiperparametre aramasi =====")
    rng = np.random.default_rng(SEED)
    rows = []

    for i, cfg in enumerate(make_configs(name, N_TRIALS, rng), start=1):
        hp = {**DEFAULT_HPARAMS[name], **cfg}
        if name == "lstm":
            hp["units2"] = hp["units1"] // 2

        data = get_data(hp["window"])
        y_tr = y_scaler.transform(data["y_train"].reshape(-1, 1))
        y_va = y_scaler.transform(data["y_val"].reshape(-1, 1))

        set_seed(SEED)
        model = build_model(name, data["X_train"].shape[1],
                            data["X_train"].shape[2], hp)
        history, secs = fit_model(
            model, data["X_train"], y_tr, data["X_val"], y_va,
            batch_size=hp["batch_size"], epochs=SEARCH_EPOCHS,
            patience=SEARCH_PATIENCE, verbose=0)
        _, m_val = evaluate(model, data["X_val"], data["y_val"], y_scaler)

        row = {**cfg,
               "val_loss": float(min(history.history["val_loss"])),
               "val_RMSE": m_val["RMSE"], "val_MAE": m_val["MAE"],
               "epochs": len(history.history["loss"]),
               "seconds": round(secs, 1)}
        rows.append(row)
        print(f"[{i}/{N_TRIALS}] {cfg} -> val_loss={row['val_loss']:.5f} "
              f"val_RMSE={row['val_RMSE']:.1f}")

        pd.DataFrame(rows).sort_values("val_loss").to_csv(
            os.path.join(RESULT_FOLDER, f"hparam_search_{name}.csv"),
            index=False)

    best = pd.DataFrame(rows).sort_values("val_loss").iloc[0]
    best_hp = {k: (int(best[k]) if float(best[k]).is_integer() else float(best[k]))
               for k in SPACE[name]}
    if name == "lstm":
        best_hp["units2"] = best_hp["units1"] // 2

    with open(os.path.join(RESULT_FOLDER, f"best_hparams_{name}.json"), "w") as f:
        json.dump(best_hp, f, indent=2)
    print(f"\nEn iyi {name}: {best_hp}  (val_loss={best['val_loss']:.5f})")

print("\nHyperparameter selection completed.")
