# ==========================================================
# 5.6 MODEL ADAPTATION TO CALCE DATASET
# ==========================================================
# Her model (LSTM, CNN-LSTM) icin 3 senaryo karsilastirilir:
#   zero_shot  : baseline'da egitilen model, CALCE'de dogrudan test edilir
#   scratch    : model sadece CALCE (CS2-33) verisiyle sifirdan egitilir
#   fine_tuned : baseline agirliklari ile baslanir, ilk ozellik cikarma
#                katmani dondurulur, CS2-33 ile dusuk ogrenme hiziyla
#                ince ayar yapilir
# Test: CS2-34 (model hic gormez)
#
# Baseline ve CALCE'nin ORTAK ozellikleri kullanilir (IR, QC, QD);
# sicaklik ve sarj suresi CALCE CS2'de bulunmadigi icin kullanilmaz.
# ==========================================================

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler

import calce_dataset_preparation as cdp      # dosya okuma / birlestirme
from models import (RESULT_FOLDER, SEEDS, FEATURE_LAYER, set_seed,
                    load_hparams, build_model, fit_model, evaluate,
                    regression_metrics, predict_rul,
                    load_baseline_windows, load_y_scaler)

# ---------------- AYARLAR ----------------
DATA_FOLDER = os.environ.get("CALCE_FOLDER", "csv_dosyalar")
cdp.DATA_FOLDER = DATA_FOLDER

FINETUNE_CELL, TEST_CELL = "CS2-33", "CS2-34"
VAL_RATIO = 0.15               # ince ayar hucresinin son %15'i dogrulama
FT_LR = 1e-4                   # ince ayar ogrenme hizi
FT_EPOCHS = int(os.environ.get("FT_EPOCHS", 100))
FT_PATIENCE = 15

# Baseline ozellik sirasi: IR, QC, QD, Tavg, Tmin, Tmax, chargetime
COMMON = [("IR", 0), ("QC", 1), ("QD", 2)]


# ---------------- CALCE VERI HAZIRLAMA ----------------
# Dosya okuma, cevrim cikarimi, temizleme, EOL ve RUL:
# calce_dataset_preparation.py
def prepare_calce():
    raw = cdp.load_battery_files()
    cells = {}
    for bid in (FINETUNE_CELL, TEST_CELL):
        table = cdp.build_cycle_table(raw[bid], bid)
        cells[bid] = cdp.clean_and_label(table, bid)

    # Ortak ozellikler: IR sadece yeterince doluysa kullanilir
    names, idx = [], []
    for name, i in COMMON:
        if all(name in c.columns and c[name].notna().mean() > 0.9
               for c in cells.values()):
            names.append(name)
            idx.append(i)
        else:
            print(f"[UYARI] {name} CALCE'de yok/eksik, ozellik listesinden cikarildi.")
    cells = {b: c.dropna(subset=names).reset_index(drop=True)
             for b, c in cells.items()}
    return cells, names, idx


def make_windows(X, y, L):
    Xw = np.array([X[i - L + 1: i + 1] for i in range(L - 1, len(X))], dtype=np.float32)
    yw = np.array([y[i] for i in range(L - 1, len(X))], dtype=np.float32)
    return Xw, yw


# ---------------- TEK CALISTIRMA ----------------
def run_one(seed, cells, names, idx, store_preds):
    rows = []
    y_scaler_b = load_y_scaler()
    x_scaler_b = joblib.load(os.path.join(RESULT_FOLDER, "x_scaler.pkl"))

    ft_df, test_df = cells[FINETUNE_CELL], cells[TEST_CELL]

    for name in ("lstm", "cnn_lstm"):
        hp = load_hparams(name)
        L = hp["window"]
        n_feat = len(names)

        # --- CALCE ince ayar hucresini kronolojik ayir ---
        split = int(len(ft_df) * (1 - VAL_RATIO))
        tr_df, va_df = ft_df.iloc[:split], ft_df.iloc[split:]
        if len(va_df) <= L:
            raise ValueError("Dogrulama bolumu pencere uzunlugundan kisa.")

        # CALCE olcekleyicileri: sadece ince ayar egitim bolumunden
        xs_c = MinMaxScaler().fit(tr_df[names].values)
        ys_c = MinMaxScaler().fit(tr_df[["RUL"]].values)

        def windows(df, scaler=None):
            X = df[names].values if scaler is None else scaler(df[names].values)
            return make_windows(X, df["RUL"].values, L)

        Xtr, ytr = windows(tr_df, xs_c.transform)
        Xva, yva = windows(va_df, xs_c.transform)
        Xte, yte = windows(test_df, xs_c.transform)
        ytr_s, yva_s = ys_c.transform(ytr.reshape(-1, 1)), ys_c.transform(yva.reshape(-1, 1))

        def record(scenario, metrics, secs, params):
            rows.append({"seed": seed, "model": name, "scenario": scenario,
                         **metrics, "train_seconds": round(secs, 1),
                         "n_parameters": params})

        # --- 1) Baseline on-egitim (ortak ozelliklerle) ---
        set_seed(seed)
        base = load_baseline_windows(L, feature_idx=idx)
        yb_tr = y_scaler_b.transform(base["y_train"].reshape(-1, 1))
        yb_va = y_scaler_b.transform(base["y_val"].reshape(-1, 1))
        pre = build_model(name, L, n_feat, hp)
        _, secs_pre = fit_model(pre, base["X_train"], yb_tr, base["X_val"], yb_va,
                                batch_size=hp["batch_size"])
        _, m = evaluate(pre, base["X_test"], base["y_test"], y_scaler_b)
        record("baseline_test", m, secs_pre, pre.count_params())

        # --- 2) Zero-shot: baseline olcekleyicileriyle dogrudan CALCE testi ---
        def to_baseline_scale(arr):
            return arr * x_scaler_b.scale_[idx] + x_scaler_b.min_[idx]
        Xte_b, _ = windows(test_df, to_baseline_scale)
        pred_zs = predict_rul(pre, Xte_b, y_scaler_b)
        record("zero_shot", regression_metrics(yte, pred_zs), 0.0, pre.count_params())

        # --- 3) Scratch: sadece CALCE ---
        set_seed(seed)
        scratch = build_model(name, L, n_feat, hp)
        _, secs = fit_model(scratch, Xtr, ytr_s, Xva, yva_s,
                            batch_size=hp["batch_size"])
        pred_sc, m = evaluate(scratch, Xte, yte, ys_c)
        record("scratch", m, secs, scratch.count_params())

        # --- 4) Fine-tuning: baseline agirliklari + ilk katman dondurulur ---
        set_seed(seed)
        ft = tf.keras.models.clone_model(pre)
        ft.set_weights(pre.get_weights())
        for layer in ft.layers:
            layer.trainable = layer.name != FEATURE_LAYER[name]
        ft.compile(optimizer=Adam(learning_rate=FT_LR), loss="mse", metrics=["mae"])
        _, secs = fit_model(ft, Xtr, ytr_s, Xva, yva_s,
                            batch_size=hp["batch_size"],
                            epochs=FT_EPOCHS, patience=FT_PATIENCE)
        pred_ft, m = evaluate(ft, Xte, yte, ys_c)
        record("fine_tuned", m, secs,
               int(sum(np.prod(w.shape) for w in ft.trainable_weights)))

        if store_preds is not None:
            store_preds[(name, "zero_shot")] = (yte, pred_zs)
            store_preds[(name, "scratch")] = (yte, pred_sc)
            store_preds[(name, "fine_tuned")] = (yte, pred_ft)
        print(f"  seed={seed} {name}: " +
              ", ".join(f"{r['scenario']} RMSE={r['RMSE']:.1f}"
                        for r in rows if r['model'] == name))
    return rows


def main():
    cells, names, idx = prepare_calce()
    print("Ortak ozellikler:", names)

    all_rows, preds = [], {}
    for k, seed in enumerate(SEEDS):
        print(f"\n=== Seed {seed} ===")
        all_rows += run_one(seed, cells, names, idx, preds if k == 0 else None)

    res = pd.DataFrame(all_rows)
    res.to_csv(os.path.join(RESULT_FOLDER, "calce_adaptation_runs.csv"), index=False)

    metrics = ["MAE", "RMSE", "MAPE", "R2", "train_seconds"]
    summary = res.groupby(["model", "scenario"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(os.path.join(RESULT_FOLDER, "calce_adaptation_summary.csv"), index=False)
    print("\n", summary.round(2).to_string(index=False))

    # --- Grafik: CS2-34 uzerinde gercek ve tahmin edilen RUL ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, name, title in zip(axes, ("lstm", "cnn_lstm"), ("LSTM", "CNN-LSTM")):
        yt = preds[(name, "scratch")][0]
        ax.plot(yt, "k-", lw=2, label="Actual")
        for sc, st in [("zero_shot", ":"), ("scratch", "--"), ("fine_tuned", "-")]:
            ax.plot(preds[(name, sc)][1], st, label=sc.replace("_", " "))
        ax.set_title(f"{title} on {TEST_CELL}")
        ax.set_xlabel("Test window index (cycle order)")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("RUL (cycles)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_FOLDER, "calce_adaptation_predictions.png"), dpi=300)
    plt.close()
    print("\nCALCE adaptation completed.")


if __name__ == "__main__":
    main()
