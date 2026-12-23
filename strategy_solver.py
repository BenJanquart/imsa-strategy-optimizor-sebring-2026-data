import numpy as np

def solve_imsa_mdp(params, min_am_laps=60):
    """
    Solves a Markov Decision Process (MDP) via Backward Induction.
    Tracks: (lap, fuel_remaining, flag_state, am_laps_bucket)
    Actions:
      0 = Stay Out (Push)
      1 = Stay Out (Fuel Save)
      2 = Pit Now (Keep Current Driver)
      3 = Pit Now (Driver Swap: Am <-> Pro)
    """
    total_laps = params["total_laps"]
    max_fuel = 33
    pro_pace = params["pro_pace"]
    am_pen = params["am_penalty"]
    deg_slope = params["deg_slope"]
    p_fcy = params["p_fcy"]
    fcy_lap_sec = params["fcy_lap_sec"]
    green_pit = params["green_pit_loss"]
    fcy_pit = params["fcy_pit_loss"]

    # Discretize Am drive-time progress into 5-lap buckets up to min_am_laps
    am_step = 5
    max_am_idx = (min_am_laps // am_step) + 1
    big_penalty = 3600.0  # 1-hour penalty if IMSA minimum Am drive-time is missed

    # State: [lap, fuel, flag (0=GF, 1=FCY), driver (0=Pro, 1=Am), am_bucket]
    V = np.full((total_laps + 2, max_fuel + 1, 2, 2, max_am_idx), np.inf)
    policy = np.zeros((total_laps + 1, max_fuel + 1, 2, 2, max_am_idx), dtype=int)

    # Terminal condition at checkered flag: penalize if Am minimum drive-time isn't met
    for am_idx in range(max_am_idx):
        shortfall = max(0, min_am_laps - (am_idx * am_step))
        V[total_laps + 1, :, :, :, am_idx] = (shortfall / min_am_laps) * big_penalty

    p_clear = 1.0 / max(2, params["avg_fcy_len"])
    P_trans = np.array([
        [1.0 - p_fcy, p_fcy],
        [p_clear, 1.0 - p_clear]
    ])

    for lap in range(total_laps, 0, -1):
        for fuel in range(0, max_fuel + 1):
            tire_age = max_fuel - fuel
            for flag in [0, 1]:
                for drv in [0, 1]:  # 0 = Pro, 1 = Am
                    drv_pen = am_pen if drv == 1 else 0.0
                    for am_idx in range(max_am_idx):
                        next_am = min(max_am_idx - 1, am_idx + (1 if (drv == 1 and lap % am_step == 0) else 0))
                        best_val = np.inf
                        best_act = 0

                        # Action 0 (Push) & Action 1 (Fuel Save)
                        for act, burn, save_pen in [(0, 1.10, 0.0), (1, 1.00, 0.35)]:
                            if fuel >= burn:
                                nf = int(round(fuel - burn))
                                cost = fcy_lap_sec if flag == 1 else (pro_pace + drv_pen + tire_age * deg_slope + save_pen)
                                fut = (
                                    P_trans[flag, 0] * V[lap + 1, nf, 0, drv, next_am] +
                                    P_trans[flag, 1] * V[lap + 1, nf, 1, drv, next_am]
                                )
                                if cost + fut < best_val:
                                    best_val = cost + fut
                                    best_act = act

                        # Action 2 (Pit Same Driver) & Action 3 (Pit + Swap Driver)
                        pit_cost = fcy_pit if flag == 1 else green_pit
                        for act, next_drv, swap_time in [(2, drv, 0.0), (3, 1 - drv, 2.5)]:
                            cost = (fcy_lap_sec if flag == 1 else (pro_pace + drv_pen)) + pit_cost + swap_time
                            fut = (
                                P_trans[flag, 0] * V[lap + 1, max_fuel - 1, 0, next_drv, next_am] +
                                P_trans[flag, 1] * V[lap + 1, max_fuel - 1, 1, next_drv, next_am]
                            )
                            if cost + fut < best_val:
                                best_val = cost + fut
                                best_act = act

                        V[lap, fuel, flag, drv, am_idx] = best_val
                        policy[lap, fuel, flag, drv, am_idx] = best_act

    return policy, V

def simulate_policy_comparison(params, policy, min_am_laps=60, n_sims=3000):
    """Runs Monte Carlo rollouts comparing the MDP Optimal Policy vs. a Fixed Rule-of-Thumb."""
    rng = np.random.default_rng(2026)
    total_laps = params["total_laps"]
    max_fuel = 33
    am_step = 5
    max_am_idx = (min_am_laps // am_step) + 1

    mdp_times = np.zeros(n_sims)
    heuristic_times = np.zeros(n_sims)

    for sim in range(n_sims):
        # Generate shared random race caution sequence so comparison is apples-to-apples
        flags = np.zeros(total_laps + 1, dtype=int)
        fcy_rem = 0
        for l in range(1, total_laps + 1):
            if fcy_rem == 0 and rng.random() < params["p_fcy"]:
                fcy_rem = rng.integers(3, params["avg_fcy_len"] + 2)
            if fcy_rem > 0:
                flags[l] = 1
                fcy_rem -= 1

        # 1. Rollout MDP Policy (starts with Am driver to clear minimum drive time early)
        t_mdp, fuel, drv, am_laps = 0.0, max_fuel, 1, 0
        for l in range(1, total_laps + 1):
            flag = flags[l]
            am_idx = min(max_am_idx - 1, am_laps // am_step)
            act = policy[l, int(round(fuel)), flag, drv, am_idx]
            drv_pen = params["am_penalty"] if drv == 1 else 0.0
            tire_age = max_fuel - fuel
            noise = rng.normal(0, 0.35)

            if act in [0, 1] and fuel >= 1.0:
                burn = 1.10 if act == 0 else 1.00
                save_pen = 0.0 if act == 0 else 0.35
                t_mdp += params["fcy_lap_sec"] if flag == 1 else (params["pro_pace"] + drv_pen + tire_age * params["deg_slope"] + save_pen + noise)
                fuel -= burn
            else:
                pit_loss = params["fcy_pit_loss"] if flag == 1 else params["green_pit_loss"]
                swap_pen = 2.5 if act == 3 else 0.0
                t_mdp += (params["fcy_lap_sec"] if flag == 1 else (params["pro_pace"] + drv_pen)) + pit_loss + swap_pen + rng.normal(0, 1.5)
                fuel = max_fuel - 1
                if act == 3:
                    drv = 1 - drv
            if drv == 1:
                am_laps += 1
        mdp_times[sim] = t_mdp

        # 2. Rollout Naive Rule-of-Thumb (Fixed 30-lap stints, pits on any FCY within 5 laps, swaps Am out after 65 laps)
        t_heur, fuel, drv, am_laps = 0.0, max_fuel, 1, 0
        for l in range(1, total_laps + 1):
            flag = flags[l]
            drv_pen = params["am_penalty"] if drv == 1 else 0.0
            tire_age = max_fuel - fuel
            noise = rng.normal(0, 0.35)
            pit_now = (fuel <= 2) or (flag == 1 and fuel <= 7 and (total_laps - l) > 25)

            if not pit_now:
                t_heur += params["fcy_lap_sec"] if flag == 1 else (params["pro_pace"] + drv_pen + tire_age * params["deg_slope"] + noise)
                fuel -= 1.10
            else:
                pit_loss = params["fcy_pit_loss"] if flag == 1 else params["green_pit_loss"]
                swap = (drv == 1 and am_laps >= min_am_laps)
                t_heur += (params["fcy_lap_sec"] if flag == 1 else (params["pro_pace"] + drv_pen)) + pit_loss + (2.5 if swap else 0.0) + rng.normal(0, 1.5)
                fuel = max_fuel - 1
                if swap:
                    drv = 0
        heuristic_times[sim] = t_heur

    return mdp_times, heuristic_times
