# ==========================================================
# 5.7 PERFORMANCE EVALUATION METRICS
# ==========================================================
# 1) Baseline test verisinde LSTM ve CNN-LSTM'i birden fazla seed ile
#    (secilen en iyi hiperparametrelerle) egitip MAE, RMSE, MAPE, R2,
#    egitim suresi ve parametre sayisini ortalama +- std olarak raporlar.
# 2) calce_adaptation.py sonuclari varsa onlari da ayni tabloda birlestirir.
# Cikti: results/final_baseline_metrics.csv, final_tables.md,
#        final_comparison.png
# ==========================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from models import (RESULT_FOLDER, SEEDS, set_seed, load_hparams, build_model,
                    fit_model, evaluate, load_baseline_windows, load_y_scaler)

MODELS = {"lstm": "LSTM", "cnn_lstm": "CNN-LSTM"}
METRICS = ["MAE", "RMSE", "MAPE", "R2"]

y_scaler = load_y_scaler()
rows = []

for name in MODELS:
    hp = load_hparams(name)
    data = load_baseline_windows(hp["window"])
    y_tr = y_scaler.transform(data["y_train"].reshape(-1, 1))
    y_va = y_scaler.transform(data["y_val"].reshape(-1, 1))
    print(f"\n{name}: {hp}")

    for seed in SEEDS:
        set_seed(seed)
        model = build_model(name, data["X_train"].shape[1],
                            data["X_train"].shape[2], hp)
        history, secs = fit_model(model, data["X_train"], y_tr,
                                  data["X_val"], y_va,
                                  batch_size=hp["batch_size"])
        _, m = evaluate(model, data["X_test"], data["y_test"], y_scaler)
        rows.append({"model": MODELS[name], "seed": seed, **m,
                     "train_seconds": round(secs, 1),
                     "n_parameters": model.count_params(),
                     "epochs": len(history.history["loss"])})
        print(f"  seed={seed}: RMSE={m['RMSE']:.1f} MAE={m['MAE']:.1f} R2={m['R2']:.3f}")

runs = pd.DataFrame(rows)
runs.to_csv(os.path.join(RESULT_FOLDER, "final_baseline_runs.csv"), index=False)

agg_cols = METRICS + ["train_seconds"]
base = runs.groupby("model")[agg_cols].agg(["mean", "std"])
base.columns = [f"{a}_{b}" for a, b in base.columns]
base["n_parameters"] = runs.groupby("model")["n_parameters"].first()
base = base.reset_index()
base.to_csv(os.path.join(RESULT_FOLDER, "final_baseline_metrics.csv"), index=False)


def fmt(mean, std, nd=2):
    return f"{mean:.{nd}f} ± {0 if pd.isna(std) else std:.{nd}f}"


# ---------------- TABLOLAR (tez icin Markdown) ----------------
lines = [f"## Table 1. Test performance on the baseline dataset "
         f"(mean ± std over {len(SEEDS)} runs)\n",
         "| Model | MAE (cycles) | RMSE (cycles) | MAPE (%) | R² | Train time (s) | Parameters |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
for _, r in base.iterrows():
    lines.append(f"| {r['model']} | {fmt(r['MAE_mean'], r['MAE_std'], 1)} | "
                 f"{fmt(r['RMSE_mean'], r['RMSE_std'], 1)} | "
                 f"{fmt(r['MAPE_mean'], r['MAPE_std'], 1)} | "
                 f"{fmt(r['R2_mean'], r['R2_std'], 3)} | "
                 f"{fmt(r['train_seconds_mean'], r['train_seconds_std'], 0)} | "
                 f"{int(r['n_parameters']):,} |")

calce_path = os.path.join(RESULT_FOLDER, "calce_adaptation_summary.csv")
calce = pd.read_csv(calce_path) if os.path.exists(calce_path) else None

if calce is not None:
    names = {"lstm": "LSTM", "cnn_lstm": "CNN-LSTM"}
    scen = {"zero_shot": "Zero-shot (baseline model)",
            "scratch": "Trained from scratch on CALCE",
            "fine_tuned": "Fine-tuned from baseline"}
    lines += ["\n## Table 2. Test performance on CALCE CS2_34 "
              "(mean ± std over runs)\n",
              "| Model | Scenario | MAE (cycles) | RMSE (cycles) | MAPE (%) | R² |",
              "| --- | --- | --- | --- | --- | --- |"]
    for m in ("lstm", "cnn_lstm"):
        for s in ("zero_shot", "scratch", "fine_tuned"):
            r = calce[(calce["model"] == m) & (calce["scenario"] == s)]
            if r.empty:
                continue
            r = r.iloc[0]
            lines.append(f"| {names[m]} | {scen[s]} | "
                         f"{fmt(r['MAE_mean'], r['MAE_std'], 1)} | "
                         f"{fmt(r['RMSE_mean'], r['RMSE_std'], 1)} | "
                         f"{fmt(r['MAPE_mean'], r['MAPE_std'], 1)} | "
                         f"{fmt(r['R2_mean'], r['R2_std'], 3)} |")

with open(os.path.join(RESULT_FOLDER, "final_tables.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))

# ---------------- GRAFIK ----------------
ncols = 2 if calce is not None else 1
fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 4.5))
axes = np.atleast_1d(axes)

axes[0].bar(base["model"], base["RMSE_mean"], yerr=base["RMSE_std"].fillna(0),
            capsize=5, color=["#4C72B0", "#DD8452"])
axes[0].set_ylabel("RMSE (cycles)")
axes[0].set_title("Baseline test set")
axes[0].grid(axis="y", alpha=0.3)

if calce is not None:
    width = 0.35
    scen_order = ["zero_shot", "scratch", "fine_tuned"]
    x = np.arange(len(scen_order))
    for k, (m, label) in enumerate(names.items()):
        sub = calce[calce["model"] == m].set_index("scenario").reindex(scen_order)
        axes[1].bar(x + (k - 0.5) * width, sub["RMSE_mean"], width,
                    yerr=sub["RMSE_std"].fillna(0), capsize=4, label=label)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Zero-shot", "From scratch", "Fine-tuned"])
    axes[1].set_ylabel("RMSE (cycles)")
    axes[1].set_title("CALCE CS2_34 test set")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULT_FOLDER, "final_comparison.png"), dpi=300)
plt.close()
print("\nPerformance evaluation completed.")
