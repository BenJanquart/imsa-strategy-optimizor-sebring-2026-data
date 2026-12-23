import numpy as np

# Fuel is tracked in tenths of a push lap, so saving fuel really extends a stint.
PUSH_BURN, SAVE_BURN = 10, 9
FCY_BURN = 5  # assumption: a yellow lap uses half the fuel of a green lap
RACE_SEC = 12 * 3600

def policy_lap(sec_left, params, horizon):
    """Turns time left on the clock into the policy's lap index."""
    avg = RACE_SEC / params["total_laps"]
    togo = np.clip(np.ceil(np.asarray(sec_left) / avg), 1, horizon).astype(int)
    return horizon - togo + 1
SAVE_PENALTY, SWAP_TIME, AM_SHORTFALL_PENALTY = 0.35, 2.5, 3600.0

def solve_imsa_mdp(params, min_am_laps=60):
    """Backward induction. policy[lap, fuel_tenths, flag, driver, am_laps_done]."""
    laps, F, A = int(RACE_SEC / params["pro_pace"]) + 10, params["max_fuel"] * 10, min_am_laps + 1
    p_fcy, p_clear = params["p_fcy"], 1.0 / max(2, params["avg_fcy_len"])
    P = np.array([[1 - p_fcy, p_fcy], [p_clear, 1 - p_clear]])
    am = np.arange(A)
    tire_age = ((F - np.arange(F + 1)) / 10.0)[:, None]

    short = min_am_laps - am
    V = np.zeros((F + 1, 2, 2, A), dtype=np.float32)  # fuel, flag, driver, am
    V[:] = np.where(short > 0, AM_SHORTFALL_PENALTY + 10.0 * short, 0.0)
    policy = np.zeros((laps + 1, F + 1, 2, 2, A), dtype=np.int8)

    for lap in range(laps, 0, -1):
        V_new = np.empty_like(V)
        for flag in (0, 1):
            EV = P[flag, 0] * V[:, 0] + P[flag, 1] * V[:, 1]  # fuel, driver, am
            for drv in (0, 1):
                next_am = np.minimum(am + drv, A - 1)
                pace = params["pro_pace"] + params["am_penalty"] * drv
                Q = np.full((4, F + 1, A), np.inf, dtype=np.float32)
                stay = ((0, FCY_BURN, 0.0),) if flag else ((0, PUSH_BURN, 0.0), (1, SAVE_BURN, SAVE_PENALTY))
                reserve = 0 if lap == laps else SAVE_BURN  # fuel for the in-lap
                for act, burn, save in stay:
                    lo = burn + reserve
                    cost = params["fcy_lap_sec"] if flag else pace + save + tire_age[lo:] * params["deg_slope"]
                    Q[act, lo:] = cost + EV[lo - burn:F + 1 - burn, drv][:, next_am]
                base = (params["fcy_lap_sec"] + params["fcy_pit_loss"]) if flag else (pace + params["green_pit_loss"])
                for act, nd, swap in ((2, drv, 0.0), (3, 1 - drv, SWAP_TIME)):
                    Q[act, FCY_BURN if flag else SAVE_BURN:] = base + swap + EV[F, nd][next_am]
                policy[lap, :, flag, drv] = np.where(np.isfinite(Q.min(axis=0)), Q.argmin(axis=0), 2)
                V_new[:, flag, drv] = Q.min(axis=0)
        V = V_new
    return policy

def simulate_policy_comparison(params, policy, min_am_laps=60, n_sims=2000):
    """Both strategies face identical cautions and noise, so the comparison is fair."""
    rng = np.random.default_rng(2026)
    laps, max_fuel = policy.shape[0] - 1, params["max_fuel"]
    F, p_clear = max_fuel * 10, 1.0 / max(2, params["avg_fcy_len"])

    flags = np.zeros((laps + 1, n_sims), dtype=int)
    for l in range(1, laps + 1):
        u = rng.random(n_sims)
        flags[l] = np.where(flags[l - 1] == 1, u >= p_clear, u < params["p_fcy"])
    noise = rng.normal(0, 0.35, (laps + 1, n_sims))
    pit_noise = rng.normal(0, 1.5, (laps + 1, n_sims))
    heur_thresh = max(5, round(max_fuel * 0.22)) * 10

    def rollout(use_mdp):
        t = np.zeros(n_sims)
        done = np.zeros(n_sims)
        fuel = np.full(n_sims, F)
        drv = np.full(n_sims, 1 if min_am_laps > 0 else 0)
        am = np.zeros(n_sims, dtype=int)
        for l in range(1, laps + 1):
            flag = flags[l]
            left = RACE_SEC - t
            active = left > 0
            if use_mdp:
                act = policy[policy_lap(left, params, laps), fuel, flag, drv, np.minimum(am, min_am_laps)]
            else:
                pit_now = (fuel <= 20) | ((flag == 1) & (fuel <= heur_thresh) & (left / (RACE_SEC / params["total_laps"]) > max_fuel - 5))
                swap = (min_am_laps > 0) & (drv == 1) & (am >= min_am_laps)
                act = np.where(pit_now, np.where(swap, 3, 2), 0)
            pit, save = act >= 2, act == 1
            pace = params["pro_pace"] + params["am_penalty"] * drv
            green = pace + np.where(
                pit, params["green_pit_loss"] + pit_noise[l],
                (F - fuel) / 10 * params["deg_slope"] + save * SAVE_PENALTY + noise[l])
            yellow = params["fcy_lap_sec"] + pit * (params["fcy_pit_loss"] + pit_noise[l])
            dur = np.where(flag == 1, yellow, green) + (act == 3) * SWAP_TIME
            done += np.clip(left / dur, 0, 1)  # includes the part-lap at the flag
            t += dur
            am += drv * active
            burn = np.where(flag == 1, FCY_BURN, np.where(save, SAVE_BURN, PUSH_BURN))
            fuel = np.where(pit, F, fuel - burn)
            drv = np.where(act == 3, 1 - drv, drv)
        return done - np.where(am < min_am_laps, AM_SHORTFALL_PENALTY / params["pro_pace"], 0.0)

    return rollout(True), rollout(False)
