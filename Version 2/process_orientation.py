#!/usr/bin/env python3
"""
Turn the raw session.csv (accel + gyro) into ORIENTATION (roll / pitch / yaw)
for each board, using a 6-axis Mahony complementary filter.

Usage:   python process_orientation.py                (uses SESSION_NAME)
         python process_orientation.py other.csv

Reads from SESSION_DIR and writes to ORIENTATION_DIR (both set below):
  <session>_orientation.csv   time_s, device, qw,qx,qy,qz, roll_deg, pitch_deg, yaw_deg,
                              rot_x_deg, rot_y_deg, rot_z_deg, euler_ok
  <session>_<board>_acc.png / _gyro.png / _orientation.png   one figure per board
                    per signal type (e.g. session1_left_acc.png)

Two ways of describing the same orientation:
  * rot_x/y/z_deg  turn about the board's own x, y, z axes since the start (see
                   board_axis_turns). No blind spot: a turn about any one axis shows
                   on that axis only, at any angle up to a full turn.
  * roll/pitch/yaw three turns applied in order (yaw, then pitch, then roll). Familiar,
                   but near +/-90 deg of pitch roll and yaw stop meaning anything
                   (gimbal lock), and past 90 deg pitch counts back down while roll
                   and yaw jump by 180. Those samples get euler_ok = 0, a WARNING
                   in the log, and red shading in the plot (see euler_angles).

All angles are RELATIVE TO THE POSE AT THE START of the recording, so keep the
board still for ~2 s after recording starts (at least 0.3 s). That rest period
is also used to estimate gyro bias.

Limits (inherent to a 6-axis IMU, no magnetometer):
  * roll & pitch are drift-free (gravity corrects them)
  * yaw is gyro-integrated only, so it slowly drifts
  * absolute position (metres) is NOT recoverable by double-integrating accel
"""
# ======================================================================
# EDIT THESE EACH SESSION
# ======================================================================
SESSION_NAME = "session1"   # reads  Session Data\<SESSION_NAME>.csv
# ======================================================================

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ------------------------------- settings -----------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = f"{SESSION_NAME}.csv"
SESSION_DIR = os.path.join(HERE, "Session Data")
ORIENTATION_DIR = os.path.join(HERE, "Processing Data", "Orientation")
SHOW_PLOTS = True            # open plot windows (PNGs are always saved too)
FS = 200.0            # output / filter rate, Hz (matches the ODR you recorded at)
BIAS_WINDOW_S = 1.0   # longest rest period used for gyro bias / gravity (see find_still_start)
MIN_STILL_S = 0.3     # shortest rest period accepted when the board is still at recording start
REST_GYRO_STD_DPS = 1.0   # "at rest" = gyro noise (std) below this ...
REST_ACC_STD_G = 0.02     # ... and accel noise (std) below this
LEFTOVER_GAP_S = 1.0  # a time jump this long within the first second of samples marks
                      # samples left over from the previous recording (see drop_leftover_start)
KP = 2.0              # accel correction strength (higher = trusts gravity more)
ACC_TRUST_BAND = 0.2  # only correct with accel when |a| is within 1 g +/- this
EULER_WARN_DEG = 70.0 # |pitch| above this: roll & yaw are unreliable (gimbal lock)
# -----------------------------------------------------------------------------


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def euler_deg(q):
    w, x, y, z = q
    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.degrees([roll, pitch, yaw])


def board_axis_turns(q):
    """
    Degrees turned about the board's own x, y and z axes since the start, one row
    per sample. q (n, 4: w, x, y, z) is relative to the start pose, so each row is
    one single turn about one axis; this splits that turn into its x, y and z
    parts (a rotation vector). There is no order of turns and no blind spot at
    90 deg: a turn about any one axis shows on that axis only. Valid up to one
    full turn (360 deg). When the board turns a lot about two axes in sequence,
    the parts describe the single equivalent turn, not the two separate turns.
    """
    q = np.array(q, dtype=float)
    if q[0, 0] < 0:
        q = -q
    # q and -q are the same orientation; keep the sign continuous over time
    same_side = np.einsum("ij,ij->i", q[1:], q[:-1]) >= 0
    q *= np.cumprod(np.concatenate([[1.0], np.where(same_side, 1.0, -1.0)]))[:, None]
    s = np.linalg.norm(q[:, 1:], axis=1)
    ang = 2.0 * np.arctan2(s, q[:, 0])                      # total turn, 0 .. 2*pi
    scale = np.where(s > 1e-9, ang / np.maximum(s, 1e-12), 2.0)
    return np.degrees(q[:, 1:] * scale[:, None])


def spans(mask):
    """[start, end) index pairs of the True runs in a boolean array."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(mask, int), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def euler_angles(q, t, label=""):
    """
    roll, pitch, yaw (deg) for each row of q, plus a mask of samples where they
    should not be trusted. Prints a WARNING with the time spans.

    Untrustworthy when:
      * |pitch| > EULER_WARN_DEG: the yaw and roll turns are then about almost the
        same direction, so how the motion is split between them is arbitrary
        (gimbal lock) and both can be far off.
      * roll and yaw both beyond +/-90 deg: the board has most likely tipped past
        90 deg of pitch. Pitch is only reported between -90 and +90, so it then
        counts back down while roll and yaw jump by 180 - the same position,
        described the other way round.
    Roll and yaw are unwrapped (they can pass +/-180, e.g. a board spinning on the
    table), but only across trustworthy samples, so a bend past 90 deg and back
    doesn't leave them at +/-360.
    """
    raw = np.array([euler_deg(qq) for qq in q])
    near_lock = np.abs(raw[:, 1]) > EULER_WARN_DEG
    folded = (np.abs(raw[:, 0]) > 90.0) & (np.abs(raw[:, 2]) > 90.0)
    bad = near_lock | folded

    eul = raw.copy()
    offset = np.zeros(3)
    for i in range(1, len(raw)):
        if not (bad[i] or bad[i - 1]):
            for k in (0, 2):                            # roll, yaw
                step = raw[i, k] - raw[i - 1, k]
                if step > 180.0:
                    offset[k] -= 360.0
                elif step < -180.0:
                    offset[k] += 360.0
        eul[i] = raw[i] + offset

    for mask, why in (
            (near_lock, f"pitch was within {90 - EULER_WARN_DEG:g} deg of +/-90 deg, so "
                        f"roll and yaw are unreliable there (gimbal lock)"),
            (folded & ~near_lock, "roll and yaw both read beyond +/-90 deg - the board most "
                                  "likely tipped past 90 deg of pitch, so pitch counts back "
                                  "down and roll and yaw jump by 180")):
        if mask.any():
            sp = [f"{t[s]:.1f}-{t[e - 1]:.1f} s" for s, e in spans(mask)]
            more = f" and {len(sp) - 5} more" if len(sp) > 5 else ""
            print(f"[{label}] WARNING: during {', '.join(sp[:5])}{more} {why}. Use the "
                  f"'turn about the board's axes' values (rot_x/y/z_deg) instead.")
    return eul, bad


def quat_from_up(a):
    """Quaternion that aligns measured 'up' (accel at rest) with world +Z."""
    a = a / np.linalg.norm(a)
    up = np.array([0.0, 0.0, 1.0])
    axis = np.cross(a, up)
    s = np.linalg.norm(axis)
    c = np.dot(a, up)
    if s < 1e-9:
        return np.array([1.0, 0, 0, 0]) if c > 0 else np.array([0.0, 1, 0, 0])
    axis /= s
    ang = np.arctan2(s, c)
    return np.concatenate([[np.cos(ang/2)], axis*np.sin(ang/2)])


def find_still_start(acc_g, gyr_dps, label=""):
    """
    Find the rest period used for the gyro bias, the gravity reference and the
    filter's starting pose. Returns (s0, n_still): the index where that period
    starts and how many samples of it to use (at most BIAS_WINDOW_S).

    * Board still when recording starts (normal case): the stillness before the
      first movement is used, even if it lasts only MIN_STILL_S. Nothing is
      thrown away, so a push that begins soon after recording starts is kept.
    * Board moving when recording starts (still being placed): the first full
      BIAS_WINDOW_S of stillness is used and everything before it is ignored.

    Uses the noise (std) rather than the level, so a constant gyro bias does not
    stop a still board from being recognised.
    """
    n_full = max(5, int(BIAS_WINDOW_S * FS))
    n_min = max(5, min(n_full, int(MIN_STILL_S * FS)))
    margin = int(0.05 * FS)          # keep clear of the first, gentle part of a move

    def quiet(n):
        # quiet[i] is True when samples i-n+1 .. i are all at rest
        gs = pd.DataFrame(gyr_dps).rolling(n).std().max(axis=1)
        as_ = pd.DataFrame(acc_g).rolling(n).std().max(axis=1)
        return ((gs < REST_GYRO_STD_DPS) & (as_ < REST_ACC_STD_G)).to_numpy()

    ok = quiet(n_min)
    if len(ok) >= n_min and ok[n_min - 1]:
        # Still from the start: use the stillness up to the first movement
        moved = np.flatnonzero(~ok[n_min - 1:])
        run_len = len(ok) if len(moved) == 0 else n_min - 1 + int(moved[0])
        if run_len >= n_full + margin:
            return 0, n_full
        n_still = max(5, min(n_full, run_len - margin))
        print(f"[{label}] WARNING: the board was still for only {n_still / FS:.2f} s "
              f"before it first moved (best: {BIAS_WINDOW_S:.1f} s or more). Using that "
              f"for gyro bias and gravity; hold the board still for ~2 s after "
              f"recording starts.")
        return 0, n_still

    hits = np.flatnonzero(quiet(n_full))
    if len(hits) == 0:
        print(f"[{label}] WARNING: the board never sat still for {BIAS_WINDOW_S:.1f} s - "
              f"gyro bias and gravity are being guessed from the first second, so "
              f"orientation/position will be unreliable. Hold the board still for "
              f"~2 s at the start of each recording.")
        return 0, n_full
    s0 = int(hits[0]) - n_full + 1
    if s0 > 0:
        print(f"[{label}] WARNING: the board was moving when recording started. It "
              f"first sat still at {s0 / FS:.1f} s, so the first {s0 / FS:.1f} s are "
              f"ignored and any movement in them is lost. Hold the board still for "
              f"~2 s after recording starts.")
    return s0, n_full


def drop_leftover_start(d, label=""):
    """
    On-board logging can return a few samples from the END of the previous
    recording at the start of this file, followed by a long jump in time. Those
    samples would stretch the time axis (uniform_series spreads samples evenly
    between the first and last timestamp), so they are removed. Only a jump
    within the first second of samples counts; files without one are returned
    unchanged.
    """
    parts, dropped, jump = [], 0, 0.0
    for _, s in d.groupby("sensor", sort=False):
        steps = np.diff(s.host_time_s.to_numpy()[: int(FS) + 1])
        gaps = np.flatnonzero(steps > LEFTOVER_GAP_S)
        if len(gaps):
            cut = int(gaps[-1]) + 1
            dropped += cut
            jump = max(jump, float(steps[gaps[-1]]))
            s = s.iloc[cut:]
        parts.append(s)
    if not dropped:
        return d
    print(f"[{label}] WARNING: removed {dropped} samples at the start of the file that "
          f"were left over from the previous recording (followed by a {jump:.0f} s jump "
          f"in time). Reconnect the board before recording again.")
    return pd.concat(parts)


def uniform_series(df):
    """
    The CSV timestamps are host-arrival times, which BLE batches/jitters, so
    they are poor for integration. Samples are spread evenly across the
    recording instead (correct on average even if a few were dropped).
    """
    n = len(df)
    t0, t1 = df.host_time_s.iloc[0], df.host_time_s.iloc[-1]
    t = np.linspace(t0, t1, n)
    return t, df[["x", "y", "z"]].to_numpy()


def mahony(acc, gyro_rad, dt, kp=None, trust=None, n_init=None):
    """
    kp may be a single gain or one gain per sample (array of length n).
    n_init: number of samples at the start, at rest, used for the starting pose
    (default: the first second). Pass the n_still from find_still_start.
    """
    n = len(acc)
    kp = KP if kp is None else kp
    per_sample_kp = np.ndim(kp) > 0
    n_init = int(FS) if n_init is None else max(1, int(n_init))
    q = quat_from_up(acc[:n_init].mean(axis=0))
    q0 = q.copy()
    out = np.zeros((n, 4))
    for i in range(n):
        a, g = acc[i], gyro_rad[i]
        an = np.linalg.norm(a)
        ok = True if trust is None else bool(trust[i])
        if ok and an > 1e-6 and abs(an - 1.0) < ACC_TRUST_BAND:
            a = a / an
            w, x, y, z = q
            v = np.array([2*(x*z - w*y), 2*(w*x + y*z), w*w - x*x - y*y + z*z])
            g = g + (kp[i] if per_sample_kp else kp) * np.cross(a, v)
        q = q + 0.5 * dt * qmul(q, np.array([0.0, *g]))
        q /= np.linalg.norm(q)
        out[i] = qmul(qconj(q0), q)   # orientation relative to the start pose
    return out

def slerp(q1, q2, u):
    """Spherical linear interpolation between unit quaternions q1 and q2 (shape (N, 4))."""
    dot = np.sum(q1 * q2, axis=1, keepdims=True)
    q2 = np.where(dot < 0.0, -q2, q2)                   # take shortest path
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    near_zero = sin_theta < 1e-6

    w1 = np.where(near_zero, 1.0 - u, np.sin((1.0 - u) * theta) / np.where(near_zero, 1.0, sin_theta))
    w2 = np.where(near_zero, u, np.sin(u * theta) / np.where(near_zero, 1.0, sin_theta))
    out = w1 * q1 + w2 * q2
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def mahony_bidirectional(acc, gyro_rad, dt, kp=None, trust=None, n_init=None):
    """Run Mahony forward and backward in time, then SLERP-blend to cancel turn drift."""
    n = len(acc)
    # 1. Forward pass (relative to start pose)
    q_fwd = mahony(acc, gyro_rad, dt, kp=kp, trust=trust, n_init=n_init)

    # 2. Backward pass (reverse time and negate gyro angular rates)
    q_bwd_rev = mahony(acc[::-1], -gyro_rad[::-1], dt, kp=kp, trust=None if trust is None else trust[::-1], n_init=n_init)
    q_bwd_from_end = q_bwd_rev[::-1]

    # Align backward pass into the same start-relative reference frame as q_fwd
    q_bwd = np.array([qmul(q_fwd[-1], qq) for qq in q_bwd_from_end])

    # 3. Blend smoothly from 100% forward at t=0 to 100% backward at t=T
    u = np.linspace(0.0, 1.0, n)[:, None]
    return slerp(q_fwd, q_bwd, u)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else INPUT_FILE
    # Relative names are looked up in the Session Data folder
    if not os.path.isabs(path):
        path = os.path.join(SESSION_DIR, path)
    if not os.path.exists(path):
        sys.exit(f"Could not find {path}\nCheck SESSION_DIR / INPUT_FILE at the "
                 f"top of this file.")
    process(path, show_plots=SHOW_PLOTS)


def process(path, show_plots=False):
    """Process one session CSV (full path); results go to ORIENTATION_DIR."""
    stem = os.path.splitext(os.path.basename(path))[0]   # prefix for output files
    df = pd.read_csv(path)
    folder = ORIENTATION_DIR
    os.makedirs(folder, exist_ok=True)

    rows, fig_data = [], {}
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

        t = np.arange(max(ta[0], tg[0]), min(ta[-1], tg[-1]), 1.0 / FS)
        acc_i = np.column_stack([np.interp(t, ta, acc[:, k]) for k in range(3)])
        gyr_i = np.column_stack([np.interp(t, tg, gyro[:, k]) for k in range(3)])

        s0, n0 = find_still_start(acc_i, gyr_i, dev)   # rest period before the first move
        t, acc_i, gyr_i = t[s0:], acc_i[s0:], gyr_i[s0:]

        bias = gyr_i[:n0].mean(axis=0)
        print(f"[{dev}] gyro bias removed (deg/s): {np.round(bias, 3)}")
        gyr_rad = np.radians(gyr_i - bias)

        #q = mahony(acc_i, gyr_rad, 1.0 / FS, n_init=n0)
        q = mahony_bidirectional(acc_i, gyr_rad, 1.0 / FS, n_init=n0)
        
        eul, euler_bad = euler_angles(q, t - t[0], dev)  # roll, pitch, yaw (deg)
        rot = board_axis_turns(q)                       # turn about board x, y, z

        # --- Algorithm / Math Debug Summary ---
        g_init = acc_i[:n0].mean(axis=0)
        g_norm = float(np.linalg.norm(g_init))
        tilt_deg = float(np.degrees(np.arccos(np.clip(abs(g_init[2]) / max(g_norm, 1e-9), -1.0, 1.0))))
        print(f"[DEBUG][{dev}][Orientation] Window: start={s0/FS:.2f}s (sample {s0}), duration={t[-1]-t[0]:.2f}s @ {FS:g}Hz, rest period used={n0/FS:.2f}s")
        print(f"[DEBUG][{dev}][Orientation] Gyro bias (deg/s): x={bias[0]:+.4f}, y={bias[1]:+.4f}, z={bias[2]:+.4f}")
        print(f"[DEBUG][{dev}][Orientation] Initial accel g0 (g): [{g_init[0]:+.4f}, {g_init[1]:+.4f}, {g_init[2]:+.4f}] | |g0|={g_norm:.4f}g (err={g_norm-1.0:+.4f}g), tilt={tilt_deg:.2f} deg")
        print(f"[DEBUG][{dev}][Orientation] Mahony filter: KP={KP}, trust_band=1.0+/-{ACC_TRUST_BAND}g | final rel angle (deg): roll={eul[-1,0]:+.2f}, pitch={eul[-1,1]:+.2f}, yaw={eul[-1,2]:+.2f}")
        print(f"[DEBUG][{dev}][Orientation] Final turn about the board's axes (deg): x={rot[-1,0]:+.2f}, y={rot[-1,1]:+.2f}, z={rot[-1,2]:+.2f} | roll/yaw unreliable for {euler_bad.mean()*100:.0f}% of the recording")

        rows.append(pd.DataFrame({
            "time_s": t - t[0], "device": dev,
            "qw": q[:, 0], "qx": q[:, 1], "qy": q[:, 2], "qz": q[:, 3],
            "roll_deg": eul[:, 0], "pitch_deg": eul[:, 1], "yaw_deg": eul[:, 2],
            "rot_x_deg": rot[:, 0], "rot_y_deg": rot[:, 1], "rot_z_deg": rot[:, 2],
            "euler_ok": (~euler_bad).astype(int),   # 0 = roll/yaw unreliable here
        }))
        fig_data[dev] = {"t": t - t[0], "acc": acc_i, "gyro": gyr_i, "eul": eul,
                         "rot": rot, "euler_bad": euler_bad}

    if not rows:
        print("No usable board data in this file, so no orientation was computed.")
        return
    out = pd.concat(rows, ignore_index=True)
    out_csv = os.path.join(folder, f"{stem}_orientation.csv")
    out.to_csv(out_csv, index=False, float_format="%.5f")

    if not show_plots:
        plt.switch_backend("Agg")

    def make_plot(dev, kind, t, data, labels, ylabel, title):
        fig, ax = plt.subplots(figsize=(10, 3.5))
        for k, name in enumerate(labels):
            ax.plot(t, data[:, k], label=name, linewidth=1)
        ax.set_xlabel("time (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{dev} - {title}")
        ax.grid(alpha=.3)
        ax.legend(loc="upper right")
        fig.tight_layout()
        fname = os.path.join(folder, f"{stem}_{dev}_{kind}.png")
        fig.savefig(fname, dpi=120)
        print(f"Wrote {fname}")

    def orientation_plot(dev, d):
        """Top: turn about the board's axes. Bottom: roll/pitch/yaw, red where unreliable."""
        t, bad = d["t"], d["euler_bad"]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
        for k, name in enumerate(("about x", "about y", "about z")):
            ax1.plot(t, d["rot"][:, k], label=name, linewidth=1)
        ax1.set_ylabel("turn (deg)")
        ax1.set_title(f"{dev} - turn about the board's own axes since the start "
                      f"(reliable at any angle)")
        for k, name in enumerate(("roll", "pitch", "yaw")):
            ax2.plot(t, d["eul"][:, k], label=name, linewidth=1)
        for s, e in spans(bad):
            ax2.axvspan(t[s], t[e - 1], color="tab:red", alpha=0.15, zorder=0)
        ax2.set_ylabel("angle (deg)")
        ax2.set_xlabel("time (s)")
        ax2.set_title(f"{dev} - roll / pitch / yaw (relative to start)"
                      + ("  -  red: unreliable here, see WARNING in the log"
                         if bad.any() else ""))
        for ax in (ax1, ax2):
            ax.grid(alpha=.3)
            ax.legend(loc="upper right")
        fig.tight_layout()
        fname = os.path.join(folder, f"{stem}_{dev}_orientation.png")
        fig.savefig(fname, dpi=120)
        print(f"Wrote {fname}")

    # One figure per board per signal type:
    #   <session>_<board>_acc.png, _gyro.png, _orientation.png
    for dev, d in fig_data.items():
        make_plot(dev, "acc", d["t"], d["acc"], ["x", "y", "z"],
                  "acceleration (g)", "accelerometer")
        make_plot(dev, "gyro", d["t"], d["gyro"], ["x", "y", "z"],
                  "angular velocity (deg/s)", "gyroscope (raw)")
        orientation_plot(dev, d)

    if show_plots:
        plt.show()
    else:
        plt.close("all")
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
