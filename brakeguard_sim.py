"""BrakeGuard AI - brake failure simulation (software proof of concept.

A loaded truck goes downhill at constant speed. Brake pressure leaks and brake
temperature rises. BrakeGuard watches the signals, warns before the brake fails,
alerts the two-wheeler rider ahead and starts emergency braking.
Run: python brakeguard_sim.py
"""

import csv
import json
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "config.json")))
EPS = 1e-9


def signals(t):
    """The 4 CAN signals before any braking response."""
    n, k = CFG["normal"], max(0.0, t - CFG["fault_start_s"])
    return (
        n["pressure_bar"] - CFG["pressure_drop_bar_per_s"] * k,
        n["temperature_c"] + CFG["temperature_rise_c_per_s"] * k,
        n["vibration_mm_s"] + CFG["vibration_rise_mm_s_per_s"] * k
    )


def status(p, temp):
    w, d = CFG["warning"], CFG["danger"]

    if p <= d["pressure_bar"] + EPS or temp >= d["temperature_c"] - EPS:
        return "DANGER"

    if p <= w["pressure_bar"] + EPS or temp >= w["temperature_c"] - EPS:
        return "WARNING"

    return "NORMAL"


def run(with_brakeguard):
    dt, v0 = CFG["dt_s"], CFG["truck_speed_kmph"] / 3.6
    vr, gap, v = CFG["rider_speed_kmph"] / 3.6, CFG["initial_gap_m"], v0

    rows, hist = [], []
    t_warn = t_danger = t_stop = t_hit = None
    dist_after_danger, min_gap = 0.0, gap

    n = int(round(CFG["duration_s"] / dt))

    for i in range(n + 1):
        t = round(i * dt, 1)

        p, temp, vib = signals(t)
        st = status(p, temp)

        if st != "NORMAL" and t_warn is None:
            t_warn = t

        if st == "DANGER" and t_danger is None:
            t_danger = t

        hist.append((t, p))
        ttf = None

        past = [h for h in hist if h[0] >= t - 5.0]

        if len(past) > 1 and past[-1][1] < past[0][1]:
            slope = (
                (past[-1][1] - past[0][1])
                / (past[-1][0] - past[0][0])
            )

            ttf = max(
                0.0,
                (p - CFG["danger"]["pressure_bar"]) / -slope
            )

        a = 0.0

        if t_danger is not None and v > 0:
            c = CFG["brakeguard"] if with_brakeguard else CFG["no_brakeguard"]

            lag = (
                c["system_delay_s"]
                if with_brakeguard
                else c["driver_reaction_s"]
            )

            if t - t_danger >= lag - EPS:
                a = c["decel_m_s2"]

        rows.append([
            t,
            round(v * 3.6, 2),
            round(p, 3),
            round(temp, 1),
            round(vib, 2),
            round(gap, 2),
            st if (with_brakeguard or st == "NORMAL") else "BrakeGuard OFF",
            None if ttf is None else round(ttf, 1)
        ])

        if t_danger is not None and v > 0:
            dist_after_danger += v * dt

        if v <= 0 and t_stop is None and t_danger is not None:
            t_stop = t

        if gap <= 0 and v > vr and t_hit is None:
            t_hit = t
            break

        gap -= (v - vr) * dt
        min_gap = min(min_gap, gap)
        v = max(0.0, v - a * dt)

        if t_danger is not None and v == 0 and t_stop is None:
            t_stop = round(t + dt, 1)

    res = {
        "run": "with_brakeguard" if with_brakeguard else "without_brakeguard",
        "warning_s": t_warn,
        "danger_s": t_danger,
        "warning_lead_time_s": (
            None if t_warn is None
            else round(t_danger - t_warn, 1)
        ),
        "gap_at_danger_m": round(
            next(r[5] for r in rows if r[0] == t_danger), 1
        ),
        "collision_at_s": t_hit
    }

    if t_hit is None:
        res.update(
            stop_time_s=t_stop,
            stopping_distance_m=round(dist_after_danger, 1),
            min_gap_m=round(min_gap, 1),
            outcome="Accident prevented, rider saved"
        )
    else:
        res.update(outcome=f"Collision at T = {t_hit} s")

    return rows, res


def save(rows, name):
    with open(os.path.join(HERE, "data", name), "w", newline="") as f:
        w = csv.writer(f)

        w.writerow([
            "t_s",
            "speed_kmph",
            "pressure_bar",
            "temperature_c",
            "vibration_mm_s",
            "gap_m",
            "ai_status",
            "time_to_failure_s"
        ])

        w.writerows(rows)


if __name__ == "__main__":

    for d in ("data", "results"):
        os.makedirs(os.path.join(HERE, d), exist_ok=True)

    a_rows, a = run(True)
    b_rows, b = run(False)

    save(a_rows, "run_with_brakeguard.csv")
    save(b_rows, "run_without_brakeguard.csv")

    json.dump(
        {
            "with_brakeguard": a,
            "without_brakeguard": b
        },
        open(os.path.join(HERE, "results", "results.json"), "w"),
        indent=2
    )

    fig, ax = plt.subplots(3, 1, figsize=(8, 9), sharex=True)

    for rows, lab, ls in (
        (a_rows, "with BrakeGuard", "-"),
        (b_rows, "without BrakeGuard", "--")
    ):
        t = [r[0] for r in rows]

        ax[0].plot(t, [r[1] for r in rows], ls, label=lab)
        ax[2].plot(t, [r[5] for r in rows], ls, label=lab)

    ax[1].plot(
        [r[0] for r in a_rows],
        [r[2] for r in a_rows],
        color="tab:orange",
        label="brake pressure (bar)"
    )

    ax2 = ax[1].twinx()

    ax2.plot(
        [r[0] for r in a_rows],
        [r[3] for r in a_rows],
        color="tab:red",
        label="brake temperature (C)"
    )

    for x in (a["warning_s"], a["danger_s"]):
        for axis in ax:
            axis.axvline(x, color="grey", ls=":")

    ax[0].set_ylabel("Truck speed (km/h)")
    ax[0].legend()

    ax[1].set_ylabel("Pressure (bar)")
    ax2.set_ylabel("Temperature (C)")

    ax[2].set_ylabel("Gap to rider (m)")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_xlabel("Time (s)")

    ax[0].set_title(
        "BrakeGuard AI simulation (dotted lines: warning, danger)"
    )

    fig.tight_layout()

    fig.savefig(
        os.path.join(HERE, "results", "brakeguard_run.png"),
        dpi=110
    )

    print(
        json.dumps(
            {
                "with_brakeguard": a,
                "without_brakeguard": b
            },
            indent=2
        )
    )
