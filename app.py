import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from etl_alkamel import load_and_calibrate, read_timecards
from strategy_solver import solve_imsa_mdp, simulate_policy_comparison, policy_lap

DATA_FILE = "23_Time Cards_Race.csv"
AM_CLASSES = {"LMP2", "GTD"}  # only these require an Am driver

st.set_page_config(page_title="IMSA Strategy Optimizer", layout="wide")
st.title("IMSA Endurance Strategy & Driver-Stint Optimizer")
st.caption("Calibrated on Official 2026 Sebring 12-Hour Al Kamel Timing Data | Markov Decision Process + Monte Carlo")
st.markdown("**Made by Ben Janquart**")

@st.cache_data
def get_classes_and_cars(path):
    raw = read_timecards(path)
    raw = raw[(raw["CLASS"] != "") & (raw["NUMBER"] != "")].drop_duplicates(["CLASS", "NUMBER"])
    cars = {}
    for cls, sub in raw.groupby("CLASS"):
        sub = sub.sort_values("NUMBER", key=lambda s: pd.to_numeric(s, errors="coerce"))
        cars[cls] = {r.NUMBER: f"#{r.NUMBER} — {r.TEAM} ({r.MANUFACTURER})" if r.TEAM else f"#{r.NUMBER}"
                     for r in sub.itertuples()}
    return cars

@st.cache_resource(max_entries=3, show_spinner="Solving strategy...")
def get_model(path, cls, car, am_req):
    params = load_and_calibrate(path, cls, car)
    if cls not in AM_CLASSES:
        params["am_penalty"] = 0.0
    policy = solve_imsa_mdp(params, am_req)
    return params, policy, *simulate_policy_comparison(params, policy, am_req)

st.sidebar.header("Race & Car Setup")
try:
    cars_by_class = get_classes_and_cars(DATA_FILE)
except Exception as e:
    st.error(f"Could not read the timing data. Error: {e}")
    st.stop()

classes = list(cars_by_class)
target_class = st.sidebar.selectbox("Class", classes, index=classes.index("GTD") if "GTD" in classes else 0)
options = cars_by_class[target_class]
numbers = list(options)
car_num = st.sidebar.selectbox("Target Car & Team", numbers, format_func=options.get,
                               index=numbers.index("023") if "023" in numbers else 0,
                               key=f"car_{target_class}")
has_am = target_class in AM_CLASSES
min_am_laps = st.sidebar.slider("Minimum Am Driver Laps (IMSA Rule)", 0, 110, 65,
                                step=5, key=f"am_{target_class}") if has_am else 0

try:
    params, policy, mdp_times, heur_times = get_model(DATA_FILE, target_class, car_num, min_am_laps)
except Exception as e:
    st.error(f"Could not run model for {target_class} #{car_num}. Error: {e}")
    st.stop()

if params["is_fallback"]:
    st.warning("No clean laps found for this car. Pace shown is a class estimate.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pro Pace", f"{params['pro_pace']:.2f}s")
if has_am:
    c1.caption(f"Am delta: +{params['am_penalty']:.2f}s/lap")
c2.metric("Tire Degradation", f"+{params['deg_slope']:.3f}s / lap")
c2.caption(f"Max fuel stint: {params['max_fuel']} laps")
c3.metric("FCY Hazard Rate", f"{params['p_fcy']*100:.2f}% / lap")
c3.caption(f"Average caution: {params['avg_fcy_len']} laps")
c4.metric("MDP Win Rate vs. Rule-of-Thumb", f"{np.mean(mdp_times > heur_times)*100:.1f}%")
c4.caption(f"Average gain: {np.mean(mdp_times - heur_times):+.2f} laps")
with st.expander("Model inputs (check these if a call looks wrong)"):
    st.json({k: round(float(params[k]), 2) for k in
             ["green_pit_loss", "fcy_pit_loss", "fcy_lap_sec", "avg_fcy_len", "p_fcy", "max_fuel", "total_laps"]})

st.divider()

CALLS = [("STAY OUT — PUSH PACE", "green"),
         ("STAY OUT — FUEL SAVE (LIFT & COAST)", "orange"),
         ("BOX THIS LAP — KEEP CURRENT DRIVER", "red"),
         ("BOX THIS LAP — DRIVER SWAP", "red")]

@st.fragment  # moving these sliders reruns only this panel
def pit_console():
    st.subheader("Live Pit-Stand Call Console")
    hours = st.slider("Time Remaining (Hours)", 0.1, 12.0, 6.0, step=0.1)
    lap = policy_lap(hours * 3600, params, policy.shape[0] - 1)
    fuel = st.slider("Remaining Fuel (Laps)", 1, params["max_fuel"],
                     min(8, params["max_fuel"]), key=f"fuel_{target_class}")
    flag = st.radio("Current Track Status", ["Green", "Full Course Yellow"], horizontal=True)
    drv = st.radio("Driver Currently in Car", ["Am (Bronze/Silver)", "Pro (Platinum/Gold)"], horizontal=True) if has_am else "Pro"
    am_done = 0
    if min_am_laps:
        am_done = st.slider("Am Driver Laps Completed So Far", 0, min_am_laps,
                            min(35, min_am_laps), key=f"done_{target_class}_{min_am_laps}")
    code = policy[lap, fuel * 10, int(flag != "Green"), int(drv.startswith("Am")), am_done]
    label, color = CALLS[code]
    if flag != "Green" and code == 0:
        label = "STAY OUT"
    st.markdown(f"### Optimal Call: :{color}[{label}]")
    st.write(f"**Lineup pace for {options[car_num]}:**")
    st.dataframe(params["driver_table"], width="stretch", hide_index=True)

col_left, col_right = st.columns([1, 1.4])
with col_left:
    pit_console()
with col_right:
    st.subheader("Laps Completed in 12 Hours (2,000 Simulated Races)")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.histogram_bin_edges(np.concatenate([mdp_times, heur_times]), bins=40)
    for times, name, color in [(mdp_times, "MDP Optimal Policy", "#1f77b4"),
                               (heur_times, "Standard Rule-of-Thumb", "#ff7f0e")]:
        ax.hist(times, bins=bins, alpha=0.6, label=name, color=color)
        ax.axvline(np.median(times), color=color, linestyle="--")
    ax.set_xlabel("Laps Completed")
    ax.set_ylabel("Simulated Race Count")
    ax.set_title(f"Sebring {target_class} Strategy Risk Profile ({options[car_num]})")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

st.divider()
st.caption("Made by Ben Janquart | IMSA Endurance Strategy & Driver-Stint Optimizer")
