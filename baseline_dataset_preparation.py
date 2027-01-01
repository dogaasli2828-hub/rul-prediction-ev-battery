# ==========================================================
# 5.2 BASELINE DATASET PREPARATION
# 100-Cycle Lithium-Ion Battery Cycle Life dataset
# ==========================================================
# Veri seti: her hucre icin ilk 100 cevrim (IR, QC, QD, sicakliklar,
# sarj suresi) ve hucrenin toplam omru (cycle_life).
#
# Adimlar:
#   1. CSV'yi oku ve bozuk sayi bicimlerini onar
#   2. Tutarsiz / eksik hucreleri kontrol et
#   3. SOH ve RUL hesapla  (RUL = cycle_life - cycle)
#   4. Hucre bazinda egitim / dogrulama / test ayrimi
#   5. Min-max normalizasyon (sadece egitim verisiyle fit)
#   6. Kayan pencere (sliding window) ile model girdileri
# ==========================================================

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import joblib

# ---------------- AYARLAR ----------------
DATA_FILE = "baseline..csv"
RESULT_FOLDER = "results"

NOMINAL_CAPACITY = 1.1          # Ah (cycle_life: kapasitenin 0.88 Ah'e dustugu cevrim)
WINDOW_LENGTH = 20              # L
SPLIT_SEED = 42
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15     # kalan %15 test
EXCLUDE_CELLS = ["b3c23"]       # cycle_life degeri tutarsiz olan hucre

FEATURES = ["IR", "QC", "QD", "Tavg", "Tmin", "Tmax", "chargetime"]

# Her kolonun fiziksel olarak makul araligi (bozuk sayilari onarmak icin)
RANGES = {
    "IR": (0.005, 0.05),
    "QC": (0.5, 1.3),
    "QD": (0.5, 1.3),
    "Tavg": (20, 50),
    "Tmin": (10, 45),
    "Tmax": (25, 70),
    "chargetime": (3, 40),
}

TR_MONTHS = {"oca": 1, "sub": 2, "şub": 2, "mar": 3, "nis": 4, "may": 5,
             "haz": 6, "tem": 7, "agu": 8, "ağu": 8, "eyl": 9, "eki": 10,
             "kas": 11, "ara": 12}

os.makedirs(RESULT_FOLDER, exist_ok=True)


# ---------------- 1. BOZUK SAYI BICIMLERINI ONARMA ----------------
# Dosya Excel'den gecmis: "1.073.174" aslinda 1.073174, "13.341.250.000"
# aslinda 13.34125 ve "29.Nis" aslinda 29.4 (Excel tarih olarak yorumlamis).
def candidates(s, lo, hi):
    s = str(s).strip()
    out = set()

    # Tarih olarak yorumlanmis degerler: "29.Nis" -> 29.4 veya 29.04
    parts = s.lower().split(".")
    if len(parts) == 2 and parts[1] in TR_MONTHS:
        m = TR_MONTHS[parts[1]]
        base = float(parts[0])
        out.add(base + m / 10 if m < 10 else base + m / 100)
        out.add(base + m / 100)
        return sorted(v for v in out if lo <= v <= hi)

    # Normal ondalik sayi
    if s.count(".") <= 1:
        try:
            out.add(float(s))
        except ValueError:
            pass

    # Noktalar binlik ayraci sanilmis: noktalari at, ondalik isaretini
    # tam kisimdan sonra (1, 2 veya 3 hane) geri koy
    digits = s.replace(".", "")
    if digits.isdigit():
        for d in (1, 2, 3):
            if len(digits) > d:
                out.add(float(digits[:d] + "." + digits[d:]))
    return sorted(v for v in out if lo <= v <= hi)


def repair_column(series, lo, hi, cell_ids):
    cands = series.map(lambda s: candidates(s, lo, hi))
    n_cand = cands.map(len)
    if (n_cand == 0).any():
        bad = series[n_cand == 0].head(5).tolist()
        raise ValueError(f"Onarilamayan degerler: {bad}")

    # Tek adayli degerler kesin; birden fazla adaylilar hucrenin
    # medyanina en yakin adaya cevrilir
    values = pd.Series(np.nan, index=series.index)
    single = n_cand == 1
    values[single] = cands[single].map(lambda c: c[0])
    med = values.groupby(cell_ids).transform("median")
    fixed = 0
    for idx in series.index[~single]:
        values[idx] = min(cands[idx], key=lambda v: abs(v - med[idx]))
        fixed += 1
    return values.astype(float), fixed


def load_and_repair(path):
    raw = pd.read_csv(path, sep=";", dtype=str)
    raw.columns = [c.strip() for c in raw.columns]
    df = pd.DataFrame({"battery_id": raw["battery_id"]})

    for col, (lo, hi) in RANGES.items():
        df[col], fixed = repair_column(raw[col], lo, hi, raw["battery_id"])
        if fixed:
            print(f"  {col}: {fixed} belirsiz deger hucre medyanina gore secildi")

    df["cycle"] = raw["cycle"].astype(float).astype(int)
    df["cycle_life"] = raw["cycle_life"].astype(float)
    df["batch"] = raw["battery_id"].str.extract(r"^(b\d+)")[0]
    return df


# ---------------- 2-3. KONTROL, SOH, RUL ----------------
def build_dataset(df):
    # cycle_life her hucre icin sabit olmali
    life_unique = df.groupby("battery_id")["cycle_life"].nunique()
    inconsistent = life_unique[life_unique > 1].index.tolist()
    print("cycle_life tutarsiz hucreler:", inconsistent)

    drop = set(EXCLUDE_CELLS) | set(inconsistent)
    df = df[~df["battery_id"].isin(drop)].copy()

    df = df.sort_values(["battery_id", "cycle"]).reset_index(drop=True)
    df = df.drop_duplicates(["battery_id", "cycle"])

    # Hucreler icindeki eksik cevrimler
    gaps = df.groupby("battery_id")["cycle"].apply(
        lambda s: int(s.max() - s.min() + 1 - len(s)))
    print(f"Eksik cevrimi olan hucre sayisi: {(gaps > 0).sum()} "
          f"(toplam {gaps.sum()} eksik cevrim)")

    df["SOH"] = df["QD"] / NOMINAL_CAPACITY
    df["RUL"] = df["cycle_life"] - df["cycle"]

    # RUL negatif olamaz
    df = df[df["RUL"] >= 0].reset_index(drop=True)
    return df


# ---------------- 4-6. AYRIM, OLCEKLEME, PENCERE ----------------
def split_cells(cell_ids, rng):
    cell_ids = np.array(sorted(cell_ids))
    rng.shuffle(cell_ids)
    n = len(cell_ids)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    return (list(cell_ids[:n_train]),
            list(cell_ids[n_train:n_train + n_val]),
            list(cell_ids[n_train + n_val:]))


def make_windows(cell_df, features, L):
    vals = cell_df[features].values
    rul = cell_df["RUL"].values
    X = [vals[i - L + 1: i + 1] for i in range(L - 1, len(cell_df))]
    y = [rul[i] for i in range(L - 1, len(cell_df))]
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def windows_for(df, cells, scaler, features, L):
    Xs, ys, ids = [], [], []
    for cid in cells:
        g = df[df["battery_id"] == cid].sort_values("cycle").copy()
        if len(g) < L:
            continue
        g[features] = scaler.transform(g[features].values)
        X, y = make_windows(g, features, L)
        Xs.append(X)
        ys.append(y)
        ids += [cid] * len(y)
    return np.concatenate(Xs), np.concatenate(ys), np.array(ids)


def main():
    print("Veri okunuyor ve onariliyor...")
    df = load_and_repair(DATA_FILE)
    print(f"Ham veri: {len(df)} satir, {df['battery_id'].nunique()} hucre")

    df = build_dataset(df)
    print(f"Temiz veri: {len(df)} satir, {df['battery_id'].nunique()} hucre")
    df.to_csv(os.path.join(RESULT_FOLDER, "processed_dataset.csv"), index=False)

    life = df.groupby("battery_id")["cycle_life"].first()
    print("\ncycle_life ozeti:\n", life.describe().round(1).to_string())

    # --- Hucre bazinda ayrim ---
    rng = np.random.default_rng(SPLIT_SEED)
    train_cells, val_cells, test_cells = split_cells(life.index, rng)
    print(f"\nHucre sayilari -> egitim: {len(train_cells)}, "
          f"dogrulama: {len(val_cells)}, test: {len(test_cells)}")

    # --- Min-max olcekleme: SADECE egitim hucreleriyle fit ---
    train_df = df[df["battery_id"].isin(train_cells)]
    x_scaler = MinMaxScaler().fit(train_df[FEATURES].values)
    y_scaler = MinMaxScaler().fit(train_df[["RUL"]].values)
    joblib.dump(x_scaler, os.path.join(RESULT_FOLDER, "x_scaler.pkl"))
    joblib.dump(y_scaler, os.path.join(RESULT_FOLDER, "y_scaler.pkl"))

    # --- Pencereler ---
    X_tr, y_tr, id_tr = windows_for(df, train_cells, x_scaler, FEATURES, WINDOW_LENGTH)
    X_va, y_va, id_va = windows_for(df, val_cells, x_scaler, FEATURES, WINDOW_LENGTH)
    X_te, y_te, id_te = windows_for(df, test_cells, x_scaler, FEATURES, WINDOW_LENGTH)

    np.savez(
        os.path.join(RESULT_FOLDER, "baseline_windows.npz"),
        X_train=X_tr, y_train=y_tr, ids_train=id_tr,
        X_val=X_va, y_val=y_va, ids_val=id_va,
        X_test=X_te, y_test=y_te, ids_test=id_te,
    )

    with open(os.path.join(RESULT_FOLDER, "baseline_info.json"), "w") as f:
        json.dump({
            "features": FEATURES,
            "window_length": WINDOW_LENGTH,
            "nominal_capacity": NOMINAL_CAPACITY,
            "train_cells": train_cells,
            "val_cells": val_cells,
            "test_cells": test_cells,
            "excluded_cells": sorted(set(EXCLUDE_CELLS)),
            "shapes": {"X_train": list(X_tr.shape),
                       "X_val": list(X_va.shape),
                       "X_test": list(X_te.shape)},
        }, f, indent=2)

    print(f"\nX_train: {X_tr.shape}  X_val: {X_va.shape}  X_test: {X_te.shape}")

    # --- Grafikler ---
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for cid, g in df.groupby("battery_id"):
        ax[0].plot(g["cycle"], g["QD"], lw=0.6, alpha=0.5)
    ax[0].set_xlabel("Cycle")
    ax[0].set_ylabel("Discharge capacity QD (Ah)")
    ax[0].set_title("Discharge capacity, first 100 cycles")
    ax[0].grid(alpha=0.3)

    ax[1].hist(life.values, bins=25, edgecolor="black")
    ax[1].set_xlabel("Cycle life")
    ax[1].set_ylabel("Number of cells")
    ax[1].set_title("Cycle life distribution")
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_FOLDER, "baseline_overview.png"), dpi=300)
    plt.close()

    print("Dataset preparation completed.")


if __name__ == "__main__":
    main()
