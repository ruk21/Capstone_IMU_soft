#!/usr/bin/env python3
"""
Estimate board POSITION on a flat plane (dead reckoning) from session.csv and
plot the X-Y path of each board.

Usage:   python process_position.py              (uses SESSION_NAME)
         python process_position.py trial2.csv

Reads  from SESSION_DIR  (imported from process_orientation.py)
Writes to   POSITION_DIR: <session>_position.csv + <session>_*_xy.png etc.

How it works
  1. Orientation (roll/pitch/yaw) from accel+gyro, as in process_orientation.py
  2. Rotate each accel sample into the START frame and subtract gravity
  3. Detect "stationary" moments (gyro ~0 and accel steady)
  4. At each stop, measure the gravity that tilt error leaked into the move and
     remove it (remove_tilt_drift; matters most for slow, multi-second moves)
  5. Integrate accel -> velocity -> position, forcing velocity to 0 whenever the
     board is stationary (zero-velocity update, ZUPT) and removing the drift
     built up during each movement segment

Coordinate frame
  Origin (0,0) = where the board starts.  Start it FLAT and still for ~2 s
  after recording begins (at least 0.3 s), and pause ~0.5 s between moves.
  x = direction the board's x-axis pointed at the start
  y = 90 deg counter-clockwise from x, as seen from above
  z = straight UP (opposite to gravity), 0 = the height where the board started
  So the X-Y plot is a top-down map and z is height above the starting point.

Honest limits
  * Height (z) drifts like x and y do. It is zeroed at every detected stop, so a
    board that rises and then rests at a new height is tracked reasonably, but
    long continuous movement is not. Set TRACK_Z = False for table-top work to
    ignore vertical motion completely.
  * Position from an IMU always drifts. Expect good shape and relative distances
    over short (seconds), pause-separated moves; expect error to grow with long
    continuous movement.
  * Yaw drifts (no magnetometer), which slowly rotates/curves the path.
  * Saturated sensors (gyro at its range limit) or dropped BLE samples corrupt
    the path. Record with GYRO_RANGE = _2000dps.
"""
# ======================================================================
# EDIT THESE EACH SESSION
# ======================================================================
SESSION_NAME = "session1"   # reads  Session Data\<SESSION_NAME>.csv
# ======================================================================

import os
import sys

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3-D projection)
import numpy as np
import pandas as pd

from process_orientation import (   # same folder as this script
    drop_leftover_start,
    find_still_start,
    FS,
    SESSION_DIR,
    mahony,
    mahony_bidirectional,
    uniform_series,
)

# ------------------------------- settings -----------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = f"{SESSION_NAME}.csv"
POSITION_DIR = os.path.join(HERE, "Processing Data", "Positioning")

SHOW_PLOTS = True        # open plot windows (PNGs are always saved too)
TRACK_Z = True          # True: track height (z) too.  False: ignore vertical motion

STILL_WINDOW_S = 0.30    # window used to decide "stationary"
GYRO_STILL_DPS = 1.0     # mean |gyro| below this  -> candidate stationary
                         # (measured: ~0.1 dps at rest, 2-20 dps sliding on a table)
LIN_STILL_MPS2 = 0.08    # mean |gravity-removed accel| below this (m/s^2) -> stationary
                         # (measured: ~0.02 at rest, 0.17+ while moving)
PASS1_KP = 0.3           # weak gravity correction for the first (stillness-finding) pass
STILL_KP = 2.0           # gravity correction strength while stationary (pass 2)
MOVE_KP = 0.05           # gravity correction while moving (pass 2); keep > 0. Higher
                         # rejects tilt drift better but treats slow pushes as tilt:
                         # 0.6 cut 3-s, 15-cm pushes by 30-45 %; 0.05 by a few %

ACC_STD_STILLNESS = 0.15     # The std of acceleration that would inidicate that you are still.  

# Worn on the body (e.g. on the knee): set from the GUI checkbox. A person standing
# still keeps swaying a little, so the table-top stop rule above (1 deg/s) never
# fires. Measured on 1D_calibration_walk (29 Nov 2026): standing 0.2-5 deg/s and
# accel std 0.02-0.2 m/s^2; stepping 17-75 deg/s and 0.3-5.7 m/s^2.
BODY_WORN = False
BODY_GYRO_STILL_DPS = 8.0    # mean |gyro| below this -> candidate stationary
BODY_ACC_STD_STILLNESS = 0.8 # accel std (m/s^2) below this -> stationary
BODY_MIN_STILL_S = 0.3       # shorter "stops" are ignored (brief lulls mid-step)

TILT_FIX = True          # remove gravity leaked by tilt error during each move (see remove_tilt_drift)
TILT_FIX_REST_S = 0.3    # rest needed after a stop to measure that leak
TILT_FIX_MAX_DEG = 1.0   # apparent tilt errors above this are not trusted (move left as is)
ACC_RANGE_G = 16.0          # synced automatically from GUI (2, 4, 8, or 16 g)
IMPACT_G_THRESH = 3.0       # g (linear accel magnitude threshold for impact)
IMPACT_JERK_THRESH = 150.0  # g/s (rate of change of linear accel for impact)

G = 9.80665              # m/s^2 per g
# -----------------------------------------------------------------------------


def rotate(q, v):
    """Rotate vectors v (n,3) by quaternions q (n,4: w,x,y,z). Body -> start frame."""
    w, x, y, z = q.T
    r = np.empty((len(q), 3, 3))
    r[:, 0, 0] = 1 - 2*(y*y + z*z); r[:, 0, 1] = 2*(x*y - w*z);   r[:, 0, 2] = 2*(x*z + w*y)
    r[:, 1, 0] = 2*(x*y + w*z);     r[:, 1, 1] = 1 - 2*(x*x + z*z); r[:, 1, 2] = 2*(y*z - w*x)
    r[:, 2, 0] = 2*(x*z - w*y);     r[:, 2, 1] = 2*(y*z + w*x);   r[:, 2, 2] = 1 - 2*(x*x + y*y)
    return np.einsum("nij,nj->ni", r, v)


def still_rule():
    """(gyro dps, accel std m/s^2, minimum stop s, label) for the current mode."""
    if BODY_WORN:
        return BODY_GYRO_STILL_DPS, BODY_ACC_STD_STILLNESS, BODY_MIN_STILL_S, "worn on body"
    return GYRO_STILL_DPS, ACC_STD_STILLNESS, 0.0, "table-top"


def detect_still(acc_g, gyro_dps):
    """Stationary = little rotation AND steady (low-variance) acceleration."""
    gyro_th, std_th, min_s, _ = still_rule()
    n = max(3, int(STILL_WINDOW_S * FS))
    gmag = pd.Series(np.linalg.norm(gyro_dps, axis=1))
    astd = pd.DataFrame(acc_g).rolling(n, center=True, min_periods=1).std().max(axis=1) * G
    g_ok = gmag.rolling(n, center=True, min_periods=1).mean() < gyro_th
    l_ok = astd < std_th
    still = (g_ok & l_ok).to_numpy().copy()
    if min_s > 0:                                   # drop brief lulls in the middle of a step
        edges = np.flatnonzero(np.diff(np.concatenate([[0], still.astype(int), [0]])))
        for s, e in zip(edges[::2], edges[1::2]):
            if e - s < int(min_s * FS):
                still[s:e] = False
    return still


def quality_warnings(dev, acc_g, gyr, still, v):
    """Print plain-language warnings when the data can't give a trustworthy path."""
    warn = []
    if np.abs(acc_g).max() >= 0.985 * ACC_RANGE_G:
        warn.append(f"accel hit {np.abs(acc_g).max():.2f} g (near +/-+/-{ACC_RANGE_G:g}g limit) - "
                    "high-speed stop or impact may be clipping")
    # BMI160 full-scale ranges (deg/s). Clipping = many samples pinned at the top.
    sat = False
    for rng_dps in (125, 250, 500, 1000, 2000):
        near_top = np.abs(gyr) >= 0.985 * rng_dps
        if near_top.sum() >= 5 and np.abs(gyr).max() <= 1.02 * rng_dps:
            sat = True
    if sat:
        warn.append("gyro appears to be saturating (flat-topped at its range limit) - "
                    "re-record with GYRO_RANGE = _2000dps or move more slowly")
    if still.mean() < 0.15:
        warn.append(f"board was stationary only {still.mean()*100:.0f}% of the time - "
                    "without pauses the drift cannot be corrected; pause ~0.5 s "
                    "between movements")
    if np.linalg.norm(v, axis=1).max() > 5:
        warn.append("estimated peak speed > 5 m/s, which is not physical for sliding "
                    "on a table - treat the path as unreliable")
    for w in warn:
        print(f"[{dev}] WARNING: {w}")


def integrate_with_zupt(a, still, dt):
    """a: (n,3) m/s^2. Returns velocity, position (n,3)."""
    n = len(a)
    v = np.zeros((n, 3))
    moving = (~still).astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], moving, [0]])))
    for s, e in zip(edges[::2], edges[1::2]):          # each [s, e) is a moving run
        seg = np.cumsum(a[s:e], axis=0) * dt
        if e < n:                                       # run ends at a stop: v must be 0
            ramp = (np.arange(1, e - s + 1) / (e - s))[:, None]
            seg = seg - ramp * seg[-1]
        v[s:e] = seg
    p = np.cumsum(v, axis=0) * dt
    return v, p


def remove_tilt_drift(a, q, acc_g, g0, basis, still, track_z=True):
    """
    Tilt error builds up during a move, so a little gravity leaks into the linear
    acceleration. Once the board rests after the stop, the leak can be measured:
    the resting accel, rotated with the orientation the filter had at the stop,
    should give zero linear accel. That leak is removed from the move, growing
    linearly from the leak at its start (normally ~0) to the leak at its end.

    integrate_with_zupt only removes a CONSTANT accel error. This one grows during
    the move, and its position error grows with the cube of the move's duration,
    so slow multi-second pushes suffer most (0.3 deg over a 5 s push ~ 10 cm).
    Moves without TILT_FIX_REST_S of rest after them, or with a leak above
    TILT_FIX_MAX_DEG, are left unchanged.
    Returns (corrected accel, tilt error in deg at each corrected stop, moves seen).
    """
    n = len(a)
    k = max(1, int(TILT_FIX_REST_S * FS))
    max_leak = np.radians(TILT_FIX_MAX_DEG) * G                # m/s^2

    def leak(q_i, rest):
        lin = ((rotate(np.repeat(q_i[None], len(rest), axis=0), rest) - g0) * G) @ basis
        return lin.mean(axis=0)

    a = a.copy()
    moving = (~still).astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], moving, [0]])))
    fixed_deg = []
    for s, e in zip(edges[::2], edges[1::2]):                  # each [s, e) is a moving run
        if e + k > n or not still[e:e + k].all():
            continue                                            # no proper rest after the stop
        end = leak(q[e - 1], acc_g[e:e + k])
        start = (leak(q[s], acc_g[s - k:s]) if s >= k and still[s - k:s].all()
                 else np.zeros(3))
        if max(np.hypot(end[0], end[1]), np.hypot(start[0], start[1])) > max_leak:
            continue
        if not track_z:
            end[2] = start[2] = 0.0
        ramp = (np.arange(e - s) / (e - s))[:, None]
        a[s:e] -= start + ramp * (end - start)
        fixed_deg.append(float(np.degrees(np.hypot(end[0], end[1]) / G)))
    return a, fixed_deg, len(edges) // 2


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else INPUT_FILE
    if not os.path.isabs(path):
        path = os.path.join(SESSION_DIR, path)
    if not os.path.exists(path):
        sys.exit(f"Could not find {path}\nCheck SESSION_DIR / INPUT_FILE.")
    process(path, show_plots=SHOW_PLOTS)


def process(path, show_plots=False):
    """Process one session CSV (full path); results go to POSITION_DIR."""
    stem = os.path.splitext(os.path.basename(path))[0]   # prefix for output files
    print(f"Position script: {os.path.abspath(__file__)} | "
          f"height (z) tracking {'ON' if TRACK_Z else 'OFF (TRACK_Z = False)'}")
    df = pd.read_csv(path)
    os.makedirs(POSITION_DIR, exist_ok=True)
    dt = 1.0 / FS

    results, tables = {}, []
    for dev, d in df.groupby("device"):
        d = drop_leftover_start(d, dev)
        n_a, n_g = int((d.sensor == "acc").sum()), int((d.sensor == "gyro").sum())
        if min(n_a, n_g) < 2 * FS or abs(n_a - n_g) > 0.05 * max(n_a, n_g):
            print(f"[{dev}] SKIPPED: file has {n_a} accel and {n_g} gyro samples. "
                  f"Both are needed in about equal numbers (>= 2 s). The recording or "
                  f"download was incomplete - record again.")
            continue
        ta, acc = uniform_series(d[d.sensor == "acc"])
        tg, gyro = uniform_series(d[d.sensor == "gyro"])
        # Effective sample rates. If these are not close to FS the time axis is wrong,
        # and every integral (angle, velocity, position) is scaled by the error.
        ra, rg = (n_a - 1) / (ta[-1] - ta[0]), (n_g - 1) / (tg[-1] - tg[0])
        print(f"[{dev}] sample rate: accel {ra:.1f} Hz, gyro {rg:.1f} Hz (expected {FS:g}); "
              f"span accel {ta[-1]-ta[0]:.1f} s, gyro {tg[-1]-tg[0]:.1f} s")
        if abs(ra - FS) > 0.05 * FS or abs(rg - FS) > 0.05 * FS:
            print(f"[{dev}] WARNING: measured rate differs from FS = {FS:g} Hz by > 5 %. "
                  f"Check ODR settings in record_two_metawear.py and FS in "
                  f"process_orientation.py; positions will be wrong until they agree.")
        t = np.arange(max(ta[0], tg[0]), min(ta[-1], tg[-1]), dt)
        acc_g = np.column_stack([np.interp(t, ta, acc[:, k]) for k in range(3)])
        gyr = np.column_stack([np.interp(t, tg, gyro[:, k]) for k in range(3)])

        s0, n0 = find_still_start(acc_g, gyr, dev)     # rest period before the first move
        t, acc_g, gyr = t[s0:], acc_g[s0:], gyr[s0:]

        gyr = gyr - gyr[:n0].mean(axis=0)                   # remove gyro bias
        g0 = acc_g[:n0].mean(axis=0)   # gravity as measured at rest at the start

        # Horizontal-plane basis from the initial "up" direction
        up = g0 / np.linalg.norm(g0)
        ref = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = ref - np.dot(ref, up) * up
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(up, e1)                               # CCW from e1 seen from above
        basis = np.column_stack([e1, e2, up])

        def plane_accel(q, flat=False):
            lin = (rotate(q, acc_g) - g0) * G               # linear accel, m/s^2
            a = lin @ basis                                 # (x, y, vertical)
            # Don't zero "small" or "spinning" samples here. Slow pushes are only
            # 0.1-0.3 m/s^2, and the board really moves while it turns (it twists
            # 20-90 deg/s while sliding; on the knee rig it swings on an arc).
            # Zeroing them cut slow_2 from 16.3 to 12.5 cm (tested 29 Nov 2026).
            if flat or not TRACK_Z:
                a[:, 2] = 0.0
            return a

        # Pass 1: gentle orientation estimate -> find the stationary moments.
        # Vertical accel is ignored here (flat=True): tilt error leaks gravity into
        # z, which would stop the board from ever being judged "still".
        #q1 = mahony(acc_g, np.radians(gyr), dt, kp=PASS1_KP)
        '''Test bidirectional'''
        # Pass 1: symmetric forward-backward orientation to cleanly isolate gravity for ZUPT
        #q1 = mahony_bidirectional(acc_g, np.radians(gyr), dt, kp=PASS1_KP)
        # With the std approach q1 is no longer needed
        still = detect_still(acc_g, gyr)
        still[:n0] = True                                   # start is stationary by definition

        # Pass 2: strong gravity correction while stationary, weak (but never zero)
        # while moving. Zero correction lets gyro error grow without limit: tilt
        # error leaks gravity into the acceleration, which is integrated twice
        # (this produced hundreds of metres of path when stops were not detected).
        # The weak gain still bounds the tilt error without cancelling real pushes.
        kp_t = np.where(still, STILL_KP, MOVE_KP)
        q_rel = mahony(acc_g, np.radians(gyr), dt, kp=kp_t, n_init=n0)
        a_plane = plane_accel(q_rel)
        if TILT_FIX:
            a_plane, tilt_deg, n_moves = remove_tilt_drift(
                a_plane, q_rel, acc_g, g0, basis, still, track_z=TRACK_Z)
            print(f"[DEBUG][{dev}][Position] Tilt-drift fix: {len(tilt_deg)}/{n_moves} moves "
                  f"corrected | tilt error at each stop (deg): "
                  f"{', '.join(f'{x:.2f}' for x in tilt_deg) or 'none'}")
        v, p = integrate_with_zupt(a_plane, still, dt)

        # --- Algorithm / Math Debug Summary ---
        g0_norm = float(np.linalg.norm(g0))
        lin_raw_max = float(np.abs(a_plane).max())
        a_moving = a_plane[~still] if (~still).any() else np.zeros((1, 3))
        print(f"[DEBUG][{dev}][Position] g0 baseline (g): [{g0[0]:+.4f}, {g0[1]:+.4f}, {g0[2]:+.4f}] | |g0|={g0_norm:.4f}g (scale err={(g0_norm-1.0)*G:+.4f} m/s^2)")
        print(f"[DEBUG][{dev}][Position] World 'up' unit vec: [{up[0]:+.4f}, {up[1]:+.4f}, {up[2]:+.4f}] | TRACK_Z={TRACK_Z}")
        gth, sth, min_s, mode = still_rule()
        print(f"[DEBUG][{dev}][Position] ZUPT thresholds ({mode}): gyro<{gth:g} dps, accel std<{sth:g} m/s^2, "
              f"win={STILL_WINDOW_S}s, min stop={min_s:g}s -> still={still.mean()*100:.1f}% ({still.sum()}/{len(still)} samples)")
        print(f"[DEBUG][{dev}][Position] Mahony gains: PASS1_KP={PASS1_KP}, STILL_KP={STILL_KP}, MOVE_KP={MOVE_KP}")
        print(f"[DEBUG][{dev}][Position] Linear accel (gravity removed, m/s^2): overall_max={lin_raw_max:.3f}, moving_peak=[x:{np.abs(a_moving[:,0]).max():.3f}, y:{np.abs(a_moving[:,1]).max():.3f}, z:{np.abs(a_moving[:,2]).max():.3f}]")
        print(f"[DEBUG][{dev}][Position] Integrated displacement (m): end=({p[-1,0]:+.3f}, {p[-1,1]:+.3f}, {p[-1,2]:+.3f}) | z_range=[{p[:,2].min():+.3f}, {p[:,2].max():+.3f}]")

        quality_warnings(dev, acc_g, gyr, still, v)
        # --- Dual-Method Impact / Initial Contact Detection (+/- 10 ms window) ---
        tt = t - t[0]                                       # time axis, also used by _report_impact
        a_mag_g = np.linalg.norm(a_plane, axis=1) / G
        jerk_gs = np.abs(np.gradient(a_mag_g, dt))
        win_10ms = max(1, int(round(0.010 * FS)))

        def _report_impact(mask, label, values, unit):
            hits = np.flatnonzero(mask)
            if len(hits) == 0:
                print(f"[DEBUG][{dev}][Impact-{label}] No events above threshold")
                return
            splits = np.flatnonzero(np.diff(hits) > int(0.25 * FS)) + 1
            for idx, ev in enumerate(np.split(hits, splits), 1):
                ic_idx = int(ev[0])
                pk_idx = int(ev[np.argmax(values[ev])])
                w0 = max(0, ic_idx - win_10ms)
                w1 = min(len(tt), ic_idx + win_10ms + 1)
                print(
                    f"[DEBUG][{dev}][Impact-{label} #{idx}] IC={tt[ic_idx]:.4f}s (sample {ic_idx}) | "
                    f"peak={values[pk_idx]:.2f} {unit} @ {tt[pk_idx]:.4f}s | "
                    f"+/-10ms=[{tt[w0]:.4f}s..{tt[w1-1]:.4f}s] ({w1-w0} samples)"
                )

        _report_impact(a_mag_g > IMPACT_G_THRESH, "Accel", a_mag_g, "g")
        _report_impact(jerk_gs > IMPACT_JERK_THRESH, "Jerk", jerk_gs, "g/s")

        path_len = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
        zinfo = (f", height {p[:, 2].min():+.2f} to {p[:, 2].max():+.2f} m, "
                 f"end z {p[-1, 2]:+.2f} m") if TRACK_Z else ""
        print(f"[{dev}] stationary {still.mean()*100:.0f}% of the time | "
              f"path length {path_len:.2f} m | end point "
              f"({p[-1,0]:.2f}, {p[-1,1]:.2f}) m{zinfo} | peak speed "
              f"{np.linalg.norm(v, axis=1).max():.2f} m/s")
        results[dev] = {"t": tt, "p": p, "still": still}
        tables.append(pd.DataFrame({
            "time_s": tt, "device": dev,
            "x_m": p[:, 0], "y_m": p[:, 1], "z_m": p[:, 2],
            "vx_mps": v[:, 0], "vy_mps": v[:, 1], "vz_mps": v[:, 2],
            "stationary": still.astype(int),
            "z_tracked": int(TRACK_Z),     # 1 = height was computed, 0 = switched off
        }))

    if not tables:
        print("No usable board data in this file, so no position was computed.")
        return
    out_csv = os.path.join(POSITION_DIR, f"{stem}_position.csv")
    pd.concat(tables, ignore_index=True).to_csv(out_csv, index=False, float_format="%.5f")

    if not show_plots:
        plt.switch_backend("Agg")

    # --- X-Y path per board (top-down map), colored by time -------------------
    for dev, r in results.items():
        p, t = r["p"], r["t"]
        fig, ax = plt.subplots(figsize=(6.5, 6))
        ax.plot(p[:, 0], p[:, 1], color="0.7", linewidth=1, zorder=1)
        sc = ax.scatter(p[:, 0], p[:, 1], c=t, s=6, cmap="viridis", zorder=2)
        ax.scatter(*p[0, :2], s=120, c="tab:green", marker="o", label="start (0, 0)", zorder=3)
        ax.scatter(*p[-1, :2], s=120, c="tab:red", marker="s", label="end", zorder=3)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_title(f"{dev} - estimated X-Y path (top-down)")
        ax.grid(alpha=.3); ax.legend(loc="best")
        fig.colorbar(sc, ax=ax, label="time (s)", shrink=0.8)
        fig.tight_layout()
        fig.savefig(os.path.join(POSITION_DIR, f"{stem}_{dev}_xy.png"), dpi=120)

        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(t, p[:, 0], label="x"); ax.plot(t, p[:, 1], label="y")
        if TRACK_Z:
            ax.plot(t, p[:, 2], label="z (up)")
        still = r["still"]                                  # shade stationary periods
        edges = np.flatnonzero(np.diff(np.concatenate([[0], still.astype(int), [0]])))
        for s, e in zip(edges[::2], edges[1::2]):
            ax.axvspan(t[s], t[min(e, len(t)) - 1], color="0.9", zorder=0)
        ax.set_xlabel("time (s)"); ax.set_ylabel("position (m)")
        ax.set_title(f"{dev} - position vs time (grey = detected stationary)")
        ax.grid(alpha=.3); ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(POSITION_DIR, f"{stem}_{dev}_position_time.png"), dpi=120)

    # --- Height (z) vs time, its own plot (only when height is tracked) ---------
    def shade_still(ax, t, still):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], still.astype(int), [0]])))
        for s_, e_ in zip(edges[::2], edges[1::2]):
            ax.axvspan(t[s_], t[min(e_, len(t)) - 1], color="0.9", zorder=0)

    written_z = []
    if TRACK_Z:
        for dev, r in results.items():
            fig, ax = plt.subplots(figsize=(10, 3.5))
            shade_still(ax, r["t"], r["still"])
            ax.axhline(0, color="0.5", linewidth=0.8)
            ax.plot(r["t"], r["p"][:, 2], color="tab:green", linewidth=1.5)
            ax.set_xlabel("time (s)"); ax.set_ylabel("height z (m)")
            ax.set_title(f"{dev} - height above start vs time (grey = detected stationary)")
            ax.grid(alpha=.3)
            fig.tight_layout()
            fname = os.path.join(POSITION_DIR, f"{stem}_{dev}_z.png")
            fig.savefig(fname, dpi=120)
            written_z.append(os.path.basename(fname))

        if len(results) > 1:
            fig, ax = plt.subplots(figsize=(10, 3.5))
            ax.axhline(0, color="0.5", linewidth=0.8)
            for dev, r in results.items():
                ax.plot(r["t"], r["p"][:, 2], label=dev, linewidth=1.5)
            ax.set_xlabel("time (s)"); ax.set_ylabel("height z (m)")
            ax.set_title("All boards - height above start vs time")
            ax.grid(alpha=.3); ax.legend(loc="upper right")
            fig.tight_layout()
            fname = os.path.join(POSITION_DIR, f"{stem}_all_z.png")
            fig.savefig(fname, dpi=120)
            written_z.append(os.path.basename(fname))
        print("Height plots: " + ", ".join(written_z))
    else:
        print("TRACK_Z is False, so no height (z) plots were made.")

    # --- 3-D path (only when height is tracked) ---------------------------------
    def equal_3d(ax, pts):
        """Same scale on all three axes so heights aren't visually exaggerated."""
        c = (pts.max(axis=0) + pts.min(axis=0)) / 2
        h = max(float(np.ptp(pts, axis=0).max()) / 2, 0.02)
        ax.set_xlim(c[0] - h, c[0] + h)
        ax.set_ylim(c[1] - h, c[1] + h)
        ax.set_zlim(c[2] - h, c[2] + h)
        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:  # noqa: BLE001  (older matplotlib)
            pass

    if TRACK_Z:
        try:
            for dev, r in results.items():
                p, t = r["p"], r["t"]
                fig = plt.figure(figsize=(6.5, 6))
                ax = fig.add_subplot(111, projection="3d")
                ax.plot(p[:, 0], p[:, 1], p[:, 2], color="0.7", linewidth=1)
                sc = ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=t, s=6, cmap="viridis")
                ax.scatter(*p[0], s=100, c="tab:green", marker="o", label="start (0, 0, 0)")
                ax.scatter(*p[-1], s=100, c="tab:red", marker="s", label="end")
                equal_3d(ax, p)
                ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z - up (m)")
                ax.set_title(f"{dev} - estimated 3-D path")
                ax.legend(loc="upper left")
                fig.colorbar(sc, ax=ax, label="time (s)", shrink=0.6, pad=0.12)
                fig.savefig(os.path.join(POSITION_DIR, f"{stem}_{dev}_3d.png"), dpi=120)

            if len(results) > 1:
                fig = plt.figure(figsize=(6.5, 6))
                ax = fig.add_subplot(111, projection="3d")
                allp = np.vstack([r["p"] for r in results.values()])
                for dev, r in results.items():
                    line, = ax.plot(r["p"][:, 0], r["p"][:, 1], r["p"][:, 2], label=dev)
                    ax.scatter(*r["p"][0], c=line.get_color(), marker="o", s=70)
                    ax.scatter(*r["p"][-1], c=line.get_color(), marker="s", s=70)
                equal_3d(ax, allp)
                ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z - up (m)")
                ax.set_title("All boards - 3-D path (circle = start, square = end)")
                ax.legend(loc="upper left")
                fig.savefig(os.path.join(POSITION_DIR, f"{stem}_all_3d.png"), dpi=120)

        except Exception as e:  # noqa: BLE001
            print(f"WARNING: could not draw the 3-D plot: {e}")

    # --- Overlay of all boards ------------------------------------------------
    if len(results) > 1:
        fig, ax = plt.subplots(figsize=(6.5, 6))
        for dev, r in results.items():
            line, = ax.plot(r["p"][:, 0], r["p"][:, 1], label=dev)
            ax.scatter(*r["p"][0, :2], c=line.get_color(), marker="o", s=80)
            ax.scatter(*r["p"][-1, :2], c=line.get_color(), marker="s", s=80)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_title("All boards - X-Y path (circle = start, square = end)")
        ax.grid(alpha=.3); ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(POSITION_DIR, f"{stem}_all_xy.png"), dpi=120)

    print(f"Wrote {out_csv} and plots to {POSITION_DIR}")
    if show_plots:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
