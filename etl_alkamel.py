import pandas as pd
import numpy as np

def parse_lap_time(t):
    """Converts 'H:MM:SS.sss', 'M:SS.sss' or 'SS.sss' strings into float seconds."""
    try:
        sec = 0.0
        for part in str(t).strip().split(":"):
            sec = sec * 60 + float(part)
        return sec
    except ValueError:
        return np.nan

def read_timecards(path):
    """Reads everything as text so car #023 and car #23 stay separate."""
    with open(path, "r", encoding="utf-8-sig") as f:
        first = f.readline()
    sep = ";" if ";" in first else ("\t" if "\t" in first else ",")
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype=str)
    df.columns = df.columns.str.replace("\ufeff", "", regex=False).str.strip().str.upper()
    for col in ["NUMBER", "CLASS", "TEAM", "MANUFACTURER", "DRIVER_NAME",
                "FLAG_AT_FL", "CROSSING_FINISH_LINE_IN_PIT"]:
        df[col] = df[col].fillna("").str.strip() if col in df.columns else ""
    return df

def load_and_calibrate(file_path="23_Time Cards_Race.csv", target_class="GTD", car_number="023"):
    df = read_timecards(file_path)
    df["DRIVER_NAME"] = df["DRIVER_NAME"].replace("", "Unknown")
    df["LAP_NUMBER"] = pd.to_numeric(df["LAP_NUMBER"], errors="coerce")
    df["LAP_SEC"] = df["LAP_TIME"].map(parse_lap_time)
    df["IN_PIT"] = df["CROSSING_FINISH_LINE_IN_PIT"] != ""
    df["FLAG"] = df["FLAG_AT_FL"]

    cdf = df[df["CLASS"] == target_class].sort_values(["NUMBER", "LAP_NUMBER"]).copy()
    cdf["OUT_LAP"] = cdf.groupby("NUMBER")["IN_PIT"].shift(1, fill_value=False)
    cdf["STINT"] = cdf.groupby("NUMBER")["OUT_LAP"].cumsum()  # a stint starts on the out-lap
    cdf["STINT_LAP"] = cdf.groupby(["NUMBER", "STINT"]).cumcount() + 1

    # Max fuel stint from mostly-green stints
    stints = cdf.groupby(["NUMBER", "STINT"]).agg(
        n=("LAP_NUMBER", "count"), fcy=("FLAG", lambda x: (x == "FCY").sum()))
    full = stints[(stints["fcy"] <= 1) & (stints["n"] >= 20)]
    if len(full) >= 5:
        max_fuel = int(np.clip(round(np.percentile(full["n"], 90)) + 2, 28, 45))
    else:
        max_fuel = {"GTP": 39, "LMP2": 38}.get(target_class, 33)

    green = cdf[(cdf["FLAG"] == "GF") & (cdf["LAP_NUMBER"] > 1) & ~cdf["IN_PIT"] & ~cdf["OUT_LAP"]]
    class_med = green["LAP_SEC"].median()
    clean = green[green["LAP_SEC"] < class_med * 1.07]

    # Degradation measured within each car+driver, so faster cars don't skew the slope
    deg_slope = 0.045
    sample = clean[clean["STINT_LAP"].between(2, max_fuel - 4)]
    if len(sample) > 10:
        g = sample.groupby(["NUMBER", "DRIVER_NAME"])
        x = sample["STINT_LAP"] - g["STINT_LAP"].transform("mean")
        y = sample["LAP_SEC"] - g["LAP_SEC"].transform("mean")
        if (x ** 2).sum() > 0:
            deg_slope = max(0.015, float((x * y).sum() / (x ** 2).sum()))

    car = clean[clean["NUMBER"] == car_number]
    is_fallback = car.empty
    if not is_fallback:
        stats = (car.groupby("DRIVER_NAME")["LAP_SEC"]
                 .agg(laps="count", median_pace="median", std="std")
                 .sort_values("median_pace").reset_index())
        if (stats["laps"] >= 10).any():
            stats = stats[stats["laps"] >= 10]  # ignore tiny samples
        pro_pace = float(stats["median_pace"].iloc[0])
        am_pace = float(stats["median_pace"].iloc[-1]) if len(stats) > 1 else pro_pace + 1.15
    else:
        pro_pace = float(class_med)
        am_pace = pro_pace + 1.15
        stats = pd.DataFrame({"DRIVER_NAME": ["Pro (estimate)", "Am (estimate)"],
                              "median_pace": [pro_pace, am_pace]})

    # Cautions from the class leader's timeline
    leader_num = cdf.groupby("NUMBER")["LAP_NUMBER"].max().idxmax()
    leader = cdf[cdf["NUMBER"] == leader_num]
    is_fcy = (leader["FLAG"] == "FCY").astype(int)
    starts = int((is_fcy.diff() == 1).sum())
    p_fcy = max(0.015, starts / max(1, int((is_fcy == 0).sum())))
    avg_fcy_len = max(3, int(round(is_fcy.sum() / max(1, starts))))

    yellow = cdf[(cdf["FLAG"] == "FCY") & ~cdf["IN_PIT"] & ~cdf["OUT_LAP"]]["LAP_SEC"].median()
    fcy_lap_sec = float(yellow) if pd.notna(yellow) else pro_pace * 1.32

    # Pit loss = in-lap + out-lap, compared with laps under the same flag
    cdf["NEXT_LAP"] = cdf.groupby("NUMBER")["LAP_SEC"].shift(-1)
    pits = cdf[cdf["IN_PIT"] & cdf["NEXT_LAP"].notna()]
    base = np.where(pits["FLAG"] == "FCY", fcy_lap_sec, class_med)
    loss = pits["LAP_SEC"] + pits["NEXT_LAP"] - 2 * base
    g_loss = loss[(pits["FLAG"] == "GF") & loss.between(35, 110)].median()
    # Lap times can't price a yellow-flag stop: the field is slow and bunches up afterwards.
    # Estimate: the field covers less ground while you're stopped, so scale by lap speed.
    g_loss = 58.0 if pd.isna(g_loss) else float(g_loss)
    y_loss = g_loss * pro_pace / fcy_lap_sec

    return {
        "total_laps": int(leader["LAP_NUMBER"].max()), "max_fuel": max_fuel,
        "pro_pace": pro_pace, "am_pace": am_pace, "am_penalty": max(0.2, am_pace - pro_pace),
        "deg_slope": deg_slope, "p_fcy": p_fcy, "avg_fcy_len": avg_fcy_len,
        "fcy_lap_sec": fcy_lap_sec,
        "green_pit_loss": g_loss,
        "fcy_pit_loss": y_loss,
        "driver_table": stats, "is_fallback": is_fallback,
    }
