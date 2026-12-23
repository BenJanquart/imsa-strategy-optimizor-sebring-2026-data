import pandas as pd
import numpy as np

def parse_lap_time(t):
    """Converts 'M:SS.sss' or 'SS.sss' strings into float seconds."""
    if pd.isna(t):
        return np.nan
    s = str(t).strip()
    if ":" in s:
        parts = s.split(":")
        return float(parts[0]) * 60.0 + float(parts[1])
    try:
        return float(s)
    except ValueError:
        return np.nan

def load_and_calibrate(file_path="23_Time Cards_Race.csv", target_class="GTD", car_number="023"):
    """
    Parses an official IMSA Al Kamel Time Cards CSV and extracts:
    - Class-specific maximum fuel stint length (max_fuel)
    - Driver-specific base pace (Pro vs. Am splits)
    - Tire degradation slope
    - Full Course Yellow (FCY) probability & average caution duration
    - Green vs. FCY pit stop time losses
    """
    with open(file_path, "r", encoding="utf-8-sig") as f:
        first_line = f.readline()
    delimiter = ";" if ";" in first_line else ("\t" if "\t" in first_line else ",")

    df = pd.read_csv(file_path, sep=delimiter, encoding="utf-8-sig")
    df.columns = df.columns.str.replace("\ufeff", "", regex=False).str.strip().str.upper()

    df["NUMBER"] = df["NUMBER"].astype(str).str.strip()
    df["CLASS"] = df["CLASS"].astype(str).str.strip()
    df["DRIVER_NAME"] = df["DRIVER_NAME"].fillna("Unknown").astype(str).str.strip()
    df["LAP_SEC"] = df["LAP_TIME"].apply(parse_lap_time)
    df["IN_PIT"] = df["CROSSING_FINISH_LINE_IN_PIT"].fillna("").astype(str).str.strip() != ""
    df["FLAG"] = df["FLAG_AT_FL"].fillna("").astype(str).str.strip()

    class_df = df[df["CLASS"] == target_class].sort_values(["NUMBER", "LAP_NUMBER"]).copy()
    class_df["OUT_LAP"] = class_df.groupby("NUMBER")["IN_PIT"].shift(1).fillna(False)
    class_df["STINT"] = class_df.groupby("NUMBER")["IN_PIT"].cumsum()
    class_df["STINT_LAP"] = class_df.groupby(["NUMBER", "STINT"]).cumcount() + 1

    # Estimate max fuel stint length from actual green-flag stints in this class
    stint_summary = class_df.groupby(["NUMBER", "STINT"]).agg(
        stint_len=("LAP_NUMBER", "count"),
        fcy_laps=("FLAG", lambda x: (x == "FCY").sum())
    ).reset_index()
    green_stints = stint_summary[(stint_summary["fcy_laps"] <= 1) & (stint_summary["stint_len"] >= 20)]

    class_fuel_defaults = {"GTP": 39, "LMP2": 38, "GTD PRO": 33, "GTD": 33}
    default_tank = class_fuel_defaults.get(target_class, 33)

    if len(green_stints) >= 5:
        measured_max = int(round(np.percentile(green_stints["stint_len"], 90))) + 2
        max_fuel = int(np.clip(measured_max, 28, 45))
    else:
        max_fuel = default_tank

    # Filter clean green-flag racing laps
    green = class_df[
        (class_df["FLAG"] == "GF") &
        (class_df["LAP_NUMBER"] > 1) &
        (~class_df["IN_PIT"]) &
        (~class_df["OUT_LAP"])
    ].copy()

    class_med = green["LAP_SEC"].median()
    clean_green = green[green["LAP_SEC"] < class_med * 1.07].copy()

    # Tire degradation slope across stints
    deg_sample = clean_green[clean_green["STINT_LAP"].between(2, max_fuel - 4)]
    if len(deg_sample) > 10:
        deg_slope, base_class_pace = np.polyfit(deg_sample["STINT_LAP"], deg_sample["LAP_SEC"], 1)
        deg_slope = max(0.015, float(deg_slope))
    else:
        deg_slope, base_class_pace = 0.045, float(class_med)

    # Extract specific car's driver lineup & pace splits (Pro vs. Am)
    car_green = clean_green[clean_green["NUMBER"] == car_number]
    if len(car_green) > 0:
        driver_stats = (
            car_green.groupby("DRIVER_NAME")["LAP_SEC"]
            .agg(laps="count", median_pace="median", std="std")
            .sort_values("median_pace")
            .reset_index()
        )
        pro_pace = float(driver_stats.iloc[0]["median_pace"])
        am_pace = float(driver_stats.iloc[-1]["median_pace"]) if len(driver_stats) > 1 else pro_pace + 1.15
    else:
        driver_stats = pd.DataFrame({
            "DRIVER_NAME": ["Pro Closer (Platinum/Gold)", "Am Driver (Bronze/Silver)"],
            "laps": [160, 150],
            "median_pace": [float(base_class_pace), float(base_class_pace) + 1.15],
            "std": [0.35, 0.55]
        })
        pro_pace = float(base_class_pace)
        am_pace = pro_pace + 1.15

    # Caution frequency & duration from class leader timeline
    leader_num = class_df.groupby("NUMBER")["LAP_NUMBER"].max().idxmax()
    leader = class_df[class_df["NUMBER"] == leader_num].sort_values("LAP_NUMBER")
    total_laps = int(leader["LAP_NUMBER"].max())
    is_fcy = (leader["FLAG"] == "FCY").astype(int)
    fcy_starts = int((is_fcy.diff() == 1).sum())
    green_laps_count = int((is_fcy == 0).sum())

    p_fcy = max(0.015, fcy_starts / max(1, green_laps_count))
    avg_fcy_len = max(3, int(round(is_fcy.sum() / max(1, fcy_starts))))
    fcy_lap_sec = float(class_df[class_df["FLAG"] == "FCY"]["LAP_SEC"].median())
    if np.isnan(fcy_lap_sec):
        fcy_lap_sec = pro_pace * 1.32

    # Pit stop losses (in-lap + out-lap excess time)
    class_df["NEXT_LAP"] = class_df.groupby("NUMBER")["LAP_SEC"].shift(-1)
    pits = class_df[class_df["IN_PIT"] & class_df["NEXT_LAP"].notna()].copy()
    pits["LOSS"] = (pits["LAP_SEC"] + pits["NEXT_LAP"]) - (2 * class_med)

    green_pit_loss = float(pits[(pits["FLAG"] == "GF") & (pits["LOSS"].between(35, 110))]["LOSS"].median())
    fcy_pit_loss = float(pits[(pits["FLAG"] == "FCY") & (pits["LOSS"].between(5, 70))]["LOSS"].median())

    return {
        "total_laps": total_laps,
        "max_fuel": max_fuel,
        "pro_pace": pro_pace,
        "am_pace": am_pace,
        "am_penalty": max(0.2, am_pace - pro_pace),
        "deg_slope": deg_slope,
        "p_fcy": p_fcy,
        "avg_fcy_len": avg_fcy_len,
        "fcy_lap_sec": fcy_lap_sec,
        "green_pit_loss": 58.0 if np.isnan(green_pit_loss) else green_pit_loss,
        "fcy_pit_loss": 24.0 if np.isnan(fcy_pit_loss) else fcy_pit_loss,
        "driver_table": driver_stats
    }

