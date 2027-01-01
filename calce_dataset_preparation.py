# ==========================================================
# CALCE CS2 (CS2_33 / CS2_34) VERI HAZIRLAMA
# ==========================================================
# Dosya yapisi (Arbin):
#   - Her .xlsx dosyasinda "Channel_..." sayfasi ham olcumleri tasir
#   - Charge_Capacity / Discharge_Capacity KUMULATIFTIR (dosya basindan beri)
#   - Cycle_Index her dosyada 1'den baslar ve bir cevrim iki dosyaya
#     bolunebilir
# Bu nedenle:
#   1. Dosyalar Date_Time'a gore kronolojik birlestirilir
#   2. Kapasite artislari (diff) hesaplanir, dosya basinda sifirlanir
#   3. Cevrimler Arbin'in Cycle_Index'ine DEGIL, desarj bolumlerine gore
#      numaralandirilir (bir cevrim = sarj + bir desarj)
#   4. Cevrim basina QD, QC, IR ve desarj ozellikleri cikarilir
#   5. Temizleme, EOL (nominal kapasitenin %80'i) ve RUL hesabi yapilir
# ==========================================================

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_FOLDER = os.environ.get("CALCE_FOLDER", "csv_dosyalar")
RESULT_FOLDER = "results"

NOMINAL_CAPACITY = 1.1          # Ah
EOL_RATIO = 0.80
EOL_CONSECUTIVE = 3             # esigin altinda ust uste kac cevrim
DISCHARGE_THRESHOLD = -0.01     # A; bundan kucuk akim = desarj
BATTERIES = ["CS2-33", "CS2-34"]

os.makedirs(RESULT_FOLDER, exist_ok=True)


# ---------------- YARDIMCI ----------------
def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def col_startswith(df, prefix):
    for c in df.columns:
        if normalize_name(c).startswith(prefix):
            return c
    return None


def find_column(df, keywords):
    for c in df.columns:
        n = normalize_name(c)
        if all(k in n for k in keywords):
            return c
    return None


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def get_battery_id(filename):
    name = filename.lower().replace("-", "_")
    if "cs2_33" in name or "cs233" in name:
        return "CS2-33"
    if "cs2_34" in name or "cs234" in name:
        return "CS2-34"
    return None


# ---------------- 1. DOSYALARI OKU ----------------
def read_file(path):
    if path.lower().endswith(".csv"):
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin1")
    else:
        xl = pd.ExcelFile(path)
        sheets = [s for s in xl.sheet_names if s.lower().startswith("channel")]
        if not sheets:
            raise ValueError(f"{path}: 'Channel' sayfasi bulunamadi.")
        df = pd.concat([xl.parse(s) for s in sheets], ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def standardize(raw, path):
    """Gerekli kolonlari standart isimlere cevirir."""
    cols = {
        "Time": col_startswith(raw, "testtime"),
        "I": col_startswith(raw, "current"),
        "V": col_startswith(raw, "voltage"),
        "QC_cum": col_startswith(raw, "chargecapacity"),
        "QD_cum": col_startswith(raw, "dischargecapacity"),
        "IR": col_startswith(raw, "internalresistance"),
    }
    missing = [k for k, v in cols.items() if v is None]
    if missing:
        raise ValueError(f"{path}: kolonlar bulunamadi: {missing}")

    df = pd.DataFrame({k: pd.to_numeric(raw[v], errors="coerce")
                       for k, v in cols.items()})
    df = df.dropna(subset=["Time", "I", "V", "QC_cum", "QD_cum"])
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)

    date_col = col_startswith(raw, "datetime")
    start = pd.to_datetime(raw[date_col].iloc[0], errors="coerce") \
        if date_col else pd.NaT
    return df, start


def load_battery_files():
    files = {}
    for fn in sorted(os.listdir(DATA_FOLDER), key=natural_key):
        if fn.startswith("~$") or not fn.lower().endswith((".csv", ".xlsx", ".xls")):
            continue
        bid = get_battery_id(fn)
        if bid is not None:
            files.setdefault(bid, []).append(os.path.join(DATA_FOLDER, fn))

    merged = {}
    for bid, paths in files.items():
        parts = []
        for p in paths:
            std, start = standardize(read_file(p), p)
            parts.append((start, p, std))

        # Kronolojik sira (dosya adlari ay_gun_yil oldugu icin ada gore
        # siralama yanlis olur)
        if all(pd.notna(x[0]) for x in parts):
            parts.sort(key=lambda x: x[0])
        else:
            print(f"[UYARI] {bid}: Date_Time okunamadi, dosya adi sirasi kullaniliyor.")
            parts.sort(key=lambda x: natural_key(os.path.basename(x[1])))

        frames = []
        for k, (_, _, std) in enumerate(parts):
            std["File_ID"] = k
            frames.append(std)
        merged[bid] = pd.concat(frames, ignore_index=True)
        print(f"{bid}: {len(parts)} dosya, {len(merged[bid])} satir")
    return merged


# ---------------- 2-4. CEVRIM TABLOSU ----------------
def build_cycle_table(df, bid):
    g = df.groupby("File_ID")
    # Kumulatif kapasitenin artisi (dosya basinda 0; negatif artis = sifirlanma)
    dQC = g["QC_cum"].diff().fillna(0).clip(lower=0)
    dQD = g["QD_cum"].diff().fillna(0).clip(lower=0)
    dt = g["Time"].diff().fillna(0).clip(lower=0)

    disc = df["I"] < DISCHARGE_THRESHOLD
    episode_start = disc & ~disc.shift(1, fill_value=False)
    episode = episode_start.cumsum()
    # Desarj satirlari kendi desarj numarasini, onceki sarj satirlari ise
    # bir sonraki desarjin cevrimini alir
    cycle = np.where(disc, episode, episode + 1)

    t = pd.DataFrame({
        "Cycle_Global": cycle, "dQC": dQC, "dQD": dQD, "dt": dt,
        "V": df["V"], "I_abs": df["I"].abs(),
        "IR": df["IR"].where(df["IR"] > 0), "disc": disc,
    })

    cycles = t.groupby("Cycle_Global").agg(
        QC=("dQC", "sum"), QD=("dQD", "sum"), IR=("IR", "mean"))
    d = t[t["disc"]].groupby("Cycle_Global").agg(
        V_dis_mean=("V", "mean"), V_dis_min=("V", "min"),
        I_dis_mean=("I_abs", "mean"), T_dis=("dt", "sum"))
    cycles = cycles.join(d, how="inner")
    cycles = cycles[cycles["QD"] > 0].reset_index().sort_values("Cycle_Global")
    print(f"{bid}: {len(cycles)} ham cevrim (desarj sayisi)")
    return cycles.reset_index(drop=True)


# ---------------- 5. TEMIZLEME, EOL, RUL ----------------
def clean_and_label(cd, bid):
    n0 = len(cd)

    # Fiziksel olmayan / kismi cevrimler
    lo, hi = 0.5 * NOMINAL_CAPACITY, 1.3 * NOMINAL_CAPACITY
    cd = cd[(cd["QD"] > lo) & (cd["QD"] < hi) &
            (cd["QC"] > lo) & (cd["QC"] < hi)].copy()

    # Hampel benzeri aykiri deger temizligi
    med = cd["QD"].rolling(11, center=True, min_periods=3).median()
    dev = (cd["QD"] - med).abs()
    mad = dev.rolling(11, center=True, min_periods=3).median()
    cd = cd[dev <= np.maximum(3 * 1.4826 * mad, 0.02)].copy()

    cd = cd.reset_index(drop=True)
    cd["Cycle"] = np.arange(1, len(cd) + 1)

    # EOL: yumusatilmis kapasite nominalin %80'ine ust uste dustugunde
    smooth = cd["QD"].rolling(5, center=True, min_periods=1).median()
    below = (smooth <= EOL_RATIO * NOMINAL_CAPACITY).astype(int)
    run = below.rolling(EOL_CONSECUTIVE).sum()
    hit = run[run == EOL_CONSECUTIVE]
    if hit.empty:
        raise ValueError(
            f"{bid}: kapasite %{int(EOL_RATIO*100)} esigine ulasmadi "
            f"(min QD = {cd['QD'].min():.3f} Ah). Tum dosyalar klasorde mi?")
    eol_cycle = int(cd.loc[hit.index[0] - (EOL_CONSECUTIVE - 1), "Cycle"])

    cd["SOH"] = cd["QD"] / NOMINAL_CAPACITY
    cd["RUL"] = eol_cycle - cd["Cycle"]
    cd = cd[cd["RUL"] >= 0].reset_index(drop=True)
    cd["Battery_ID"] = bid
    print(f"{bid}: temizleme {n0} -> {len(cd)} cevrim, EOL cevrimi = {eol_cycle}, "
          f"ilk QD = {cd['QD'].iloc[0]:.3f} Ah")
    return cd


def prepare_all():
    raw = load_battery_files()
    return {bid: clean_and_label(build_cycle_table(raw[bid], bid), bid)
            for bid in BATTERIES if bid in raw}


def main():
    tables = prepare_all()
    all_data = pd.concat(tables.values(), ignore_index=True)
    all_data.to_csv(os.path.join(RESULT_FOLDER, "calce_processed_dataset.csv"),
                    index=False)

    plt.figure(figsize=(8, 5))
    for bid, cd in tables.items():
        plt.plot(cd["Cycle"], cd["QD"], label=bid)
    plt.axhline(EOL_RATIO * NOMINAL_CAPACITY, color="red", ls="--", label="EOL (80%)")
    plt.xlabel("Cycle")
    plt.ylabel("Discharge capacity (Ah)")
    plt.title("CALCE capacity degradation")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_FOLDER, "calce_capacity_degradation.png"), dpi=300)
    plt.close()
    print("\nCALCE dataset preparation completed.")
    print(all_data.head())


if __name__ == "__main__":
    main()
