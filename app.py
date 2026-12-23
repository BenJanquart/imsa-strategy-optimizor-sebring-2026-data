import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from etl_alkamel import load_and_calibrate
from strategy_solver import solve_imsa_mdp, simulate_policy_comparison

st.set_page_config(page_title="IMSA GTD Strategy Optimizer", layout="wide")
st.title("IMSA Endurance Strategy & Driver-Stint Optimizer")
st.caption("Calibrated on Official 2026 Sebring 12-Hour Al Kamel Timing Data | Markov Decision Process + Monte Carlo")
st.markdown("**Made by Ben Janquart**")

# Sidebar Controls
st.sidebar.header("1. Race & Car Setup")
csv_path = st.sidebar.text_input("Al Kamel CSV Path", value="23_Time Cards_Race.csv")
target_class = st.sidebar.selectbox("Class", ["GTD", "GTDPRO", "LMP2", "GTP"], index=0)
car_num = st.sidebar.text_input("Target Car Number", value="023")
min_am_laps = st.sidebar.slider("Minimum Am Driver Laps (IMSA Rule)", 30, 110, 65, step=5)

@st.cache_data
def get_calibrated_model(path, cls, car, am_req):
    params = load_and_calibrate(path, cls, car)
    policy, V = solve_imsa_mdp(params, min_am_laps=am_req)
    mdp_t, heur_t = simulate_policy_comparison(params, policy, min_am_laps=am_req, n_sims=2000)
    return params, policy, mdp_t, heur_t

try:
    params, policy, mdp_times, heur_times = get_calibrated_model(csv_path, target_class, car_num, min_am_laps)
except Exception as e:
    st.error(f"Could not load `{csv_path}`. Place your Al Kamel CSV in the app folder. Error: {e}")
    st.stop()

# Top KPI Cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Pro Closer Pace", f"{params['pro_pace']:.2f}s", f"Am Delta: +{params['am_penalty']:.2f}s/lap")
c2.metric("Tire Degradation", f"+{params['deg_slope']:.4f}s / lap", f"Max Fuel Stint: {params['max_fuel']} laps")
c3.metric("FCY Hazard Rate", f"{params['p_fcy']*100:.2f}% / lap", f"Avg {params['avg_fcy_len']} laps")
win_rate = np.mean(mdp_times < heur_times) * 100
time_saved = np.median(heur_times) - np.median(mdp_times)
c4.metric("MDP Win Rate vs. Rule-of-Thumb", f"{win_rate:.1f}%", f"{time_saved:+.1f}s median gain")

st.divider()

# Live Pit-Stand Decision Console
col_left, col_right = st.columns([1, 1.4])

with col_left:
    st.subheader("Live Pit-Stand Call Console")
    cur_lap = st.slider("Current Race Lap", 1, params["total_laps"], params["total_laps"] // 2)
    cur_fuel = st.slider(
    "Remaining Fuel (Laps)",
    1,
    params["max_fuel"],
    min(8, params["max_fuel"]),
    key=f"fuel_slider_{target_class}"
)
    cur_flag = st.radio("Current Track Status", ["Green Flag (GF)", "Full Course Yellow (FCY)"], horizontal=True)
    cur_drv = st.radio("Driver Currently in Car", ["Am Driver (Bronze/Silver)", "Pro Closer (Platinum/Gold)"], horizontal=True)
    am_done = st.slider("Am Driver Laps Completed So Far", 0, min_am_laps, 35)

    flag_idx = 1 if "FCY" in cur_flag else 0
    drv_idx = 1 if "Am" in cur_drv else 0
    am_idx = min((min_am_laps // 5), am_done // 5)

    rec_code = policy[cur_lap, cur_fuel, flag_idx, drv_idx, am_idx]
    rec_map = {
        0: ("STAY OUT — PUSH PACE", "green"),
        1: ("STAY OUT — FUEL SAVE (LIFT & COAST)", "orange"),
        2: ("BOX THIS LAP — KEEP CURRENT DRIVER", "red"),
        3: ("BOX THIS LAP — DRIVER SWAP (PRO <-> AM)", "red")
    }
    label, color = rec_map[rec_code]
    st.markdown(f"### Optimal Call: :{color}[{label}]")

    st.write("**Extracted Lineup Pace (from Al Kamel CSV):**")
    st.dataframe(params["driver_table"], use_container_width=True, hide_index=True)

with col_right:
    st.subheader("12-Hour Finish Time Distribution (2,000 Simulated Races)")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(mdp_times / 60.0, bins=40, alpha=0.65, label="MDP Optimal Policy", color="#1f77b4")
    ax.hist(heur_times / 60.0, bins=40, alpha=0.55, label="Standard Rule-of-Thumb", color="#ff7f0e")
    ax.axvline(np.median(mdp_times) / 60.0, color="#1f77b4", linestyle="--", linewidth=1.5)
    ax.axvline(np.median(heur_times) / 60.0, color="#ff7f0e", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Total Race Time (Minutes)")
    ax.set_ylabel("Simulated Race Count")
    ax.set_title(f"Sebring {target_class} Strategy Risk Profile (Car #{car_num})")
    ax.legend()
    st.pyplot(fig)
