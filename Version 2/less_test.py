#!/usr/bin/env python3
"""
LESS test - step 1: the angle between the two IMUs (knee flexion)

This is the first piece of the Landing Error Scoring System (LESS) work. For now
it does ONE thing: given a single recording that contains BOTH boards (femur /
thigh sensor and tibia / shank sensor), it works out the angle between the two
sensors over time, relative to the pose they were in at the start.

Record both boards together (tick both boxes in the GUI, or run
record_two_metawear.py with both in DEVICES) so they land in one CSV. Stand with
the knee in its reference pose and hold still for ~2 s at the start of the
recording; that still moment is the 0 deg reference, so the number you get is the
CHANGE in knee angle from that pose (e.g. stand straight -> 0 deg, land in deep
flexion -> a large angle).

What it reports
  knee_angle_deg   the single angle between the two sensors (always >= 0). This is
                   the total 3-D rotation between them, measured from the start
                   pose. For a knee that mostly bends, this is the flexion angle.
  rel_x/y/z_deg    that same relative rotation split into turns about the femur
                   sensor's own axes, so flexion can be read off one axis later.

Honest limits (6-axis IMUs, no magnetometer)
  * Flexion/extension is a tilt relative to gravity. Both sensors feel the same
    gravity, so this part is drift-free and trustworthy.
  * Twisting about the leg's long axis (internal/external rotation) relies on the
    gyroscope's heading, which drifts and has an unknown offset between the two
    sensors. Treat the near-vertical axis component as unreliable.
  * The angle is referenced to the start pose, so the boards MUST be still
    together for ~1-2 s at the beginning. It measures change, not an absolute
    anatomical angle.
  * This step does not yet pick out the value at initial contact; that comes next
    (it will sample this same angle at the detected impact).
"""
# ======================================================================
# EDIT THESE EACH SESSION
# ======================================================================
SESSION_NAME = "session1"   # reads Session Data\<SESSION_NAME>.csv (must have BOTH boards)
FEMUR_LABEL = "left"        # board on the thigh   (label from record_two_metawear.DEVICES)
TIBIA_LABEL = "right"       # board on the shank
# ======================================================================

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reuse the orientation filter and quaternion helpers so behaviour matches the
# rest of the pipeline. (ori.FS etc. are read at call time, so the GUI can set
# the sample rate before calling process().)
import process_orientation as ori
from process_orientation import board_axis_turns, find_still_start, mahony, qconj, qmul, spans
# process_position gives the vectorised quaternion rotate() and the SAME impact
# thresholds the rest of the pipeline uses (the GUI sets pos.IMPACT_* before
# calling, so initial-contact detection here matches the position script).
import process_position as pos
from process_position import rotate

# ------------------------------- settings -----------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = f"{SESSION_NAME}.csv"
ANGLE_DIR = os.path.join(HERE, "Processing Data", "LESS")
SHOW_PLOTS = True            # open plot windows (PNGs are always saved too)
TWIST_WARN_FRAC = 0.35       # warn if the (unreliable) long-axis twist is more than
                             # this fraction of the total angle
IMPACT_LABEL = "left"        # detect impacts on THIS board only: the lower (tibia /
                             # shank) sensor that takes the ground-contact spike. In
                             # this rig that is the F3:FA:18:F7:61:32 board, recorded
                             # as 'left'. The GUI sets this to whichever label is F3.
# -----------------------------------------------------------------------------


def _detect_impacts(lin_g, dt, g_th, jerk_th, skip):
    """
    Find initial-contact events from the linear-accel magnitude (gravity removed,
    in g). Same test as process_position: a sample counts as impact when |a| is
    above g_th OR its jerk is above jerk_th. Samples within `skip` of the start
    (the calibration still window) are ignored. Returns the index of the FIRST
    sample of each impact event (events >0.25 s apart are separate).
    """
    jerk = np.abs(np.gradient(lin_g, dt))
    mask = (lin_g > g_th) | (jerk > jerk_th)
    if skip:
        mask[:skip] = False
    hits = np.flatnonzero(mask)
    if len(hits) == 0:
        return [], jerk
    splits = np.flatnonzero(np.diff(hits) > int(0.25 / dt)) + 1
    return [int(ev[0]) for ev in np.split(hits, splits)], jerk


def _resample(d, grid, dt):
    """Interpolate one board's acc (g) and gyro (deg/s) onto a shared time grid."""
    ta, acc = ori.uniform_series(d[d.sensor == "acc"])
    tg, gyr = ori.uniform_series(d[d.sensor == "gyro"])
    acc_i = np.column_stack([np.interp(grid, ta, acc[:, k]) for k in range(3)])
    gyr_i = np.column_stack([np.interp(grid, tg, gyr[:, k]) for k in range(3)])
    return acc_i, gyr_i, (ta[0], ta[-1], tg[0], tg[-1])


def _orientation(acc_i, gyr_i, n0, dt):
    """Body->start quaternion per sample (same recipe as process_orientation)."""
    bias = gyr_i[:n0].mean(axis=0)                 # gyro bias from the still start
    gyr_rad = np.radians(gyr_i - bias)
    return mahony(acc_i, gyr_rad, dt, n_init=n0)


def _counts_ok(d, label):
    n_a = int((d.sensor == "acc").sum())
    n_g = int((d.sensor == "gyro").sum())
    if min(n_a, n_g) < 2 * ori.FS or abs(n_a - n_g) > 0.05 * max(n_a, n_g):
        print(f"[{label}] SKIPPED: {n_a} accel and {n_g} gyro samples - need both in "
              f"about equal numbers (>= 2 s). Record again with this board.")
        return False
    return True


def process(path, show_plots=False):
    """Process one two-board CSV (full path); results go to ANGLE_DIR.

    Returns a dict with the time axis and angle series (used later to read the
    angle at initial contact), or None if the file can't be used.
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    dt = 1.0 / ori.FS
    df = pd.read_csv(path)
    os.makedirs(ANGLE_DIR, exist_ok=True)

    have = set(df.device.unique())
    missing = [lbl for lbl in (FEMUR_LABEL, TIBIA_LABEL) if lbl not in have]
    if missing:
        print(f"This LESS step needs BOTH boards in one file. Missing: {', '.join(missing)}. "
              f"Found: {', '.join(sorted(have)) or 'none'}. Record the femur ('{FEMUR_LABEL}') "
              f"and tibia ('{TIBIA_LABEL}') boards together, or fix FEMUR_LABEL / TIBIA_LABEL.")
        return None

    dF, dT = df[df.device == FEMUR_LABEL], df[df.device == TIBIA_LABEL]
    if not (_counts_ok(dF, FEMUR_LABEL) and _counts_ok(dT, TIBIA_LABEL)):
        return None

    # Shared time grid over the span both boards cover, so samples line up.
    boundsF = ori.uniform_series(dF[dF.sensor == "acc"])[0]
    boundsT = ori.uniform_series(dT[dT.sensor == "acc"])[0]
    t0 = max(boundsF[0], boundsT[0])
    t1 = min(boundsF[-1], boundsT[-1])
    grid = np.arange(t0, t1, dt)

    accF, gyrF, _ = _resample(dF, grid, dt)
    accT, gyrT, _ = _resample(dT, grid, dt)

    # One shared "still start": the later of the two boards settling. Everything
    # before it (standing up, fidgeting) is dropped so index 0 is the reference.
    s0F, n0F = find_still_start(accF, gyrF, FEMUR_LABEL)
    s0T, n0T = find_still_start(accT, gyrT, TIBIA_LABEL)
    s0 = max(s0F, s0T)
    n0 = max(5, min(n0F, n0T))
    grid, accF, gyrF, accT, gyrT = grid[s0:], accF[s0:], gyrF[s0:], accT[s0:], gyrT[s0:]
    if len(grid) < n0 + int(0.5 * ori.FS):
        print("Not enough data after the boards settle - record a longer, stiller start.")
        return None

    qF = _orientation(accF, gyrF, n0, dt)          # femur body -> femur start
    qT = _orientation(accT, gyrT, n0, dt)          # tibia body -> tibia start
    g0F = accF[:n0].mean(axis=0)                   # femur gravity at the still start

    # Relative rotation between the two sensors, zeroed at the still start. Both
    # qF[0] and qT[0] are ~identity, so q_rel[0] is ~identity (0 deg) whatever the
    # mounting. The ANGLE BETWEEN THE SENSORS is the quaternion angle of q_rel:
    # for a unit quaternion (w,x,y,z) the rotation it represents is 2*arccos(w).
    q_rel = np.array([qmul(qconj(qF[i]), qT[i]) for i in range(len(grid))])
    q_rel[q_rel[:, 0] < 0] *= -1.0                 # q and -q are the same rotation; pick w >= 0
    knee_angle = np.degrees(2.0 * np.arccos(np.clip(q_rel[:, 0], -1.0, 1.0)))

    # Same rotation as a rotation vector in the femur frame (its length also equals
    # the quaternion angle above). Split it, using the femur's measured gravity, into
    #   twist   = rotation about the leg's long axis (~vertical when standing) and
    #   flexion = the rest (bend/ab-adduction).
    # Projecting on gravity makes this independent of how the sensor is clocked on
    # the limb. Flexion is gravity-stabilised (reliable); twist is gyro heading only
    # (drifts, no magnetometer).
    rel = board_axis_turns(q_rel)                  # deg, rotation vector in femur frame
    ghatF = g0F / np.linalg.norm(g0F)
    twist_signed = rel @ ghatF                     # deg about the vertical / long axis
    twist = np.abs(twist_signed)
    flexion = np.linalg.norm(rel - np.outer(twist_signed, ghatF), axis=1)

    t = grid - grid[0]
    i_peak = int(np.argmax(knee_angle))
    frac = (twist[i_peak] / knee_angle[i_peak]) if knee_angle[i_peak] > 1 else 0.0

    # --- knee angle at EACH impact ---------------------------------------------
    # Impacts are detected on ONE board only - the lower (tibia) sensor named by
    # IMPACT_LABEL - from its linear-accel magnitude (gravity removed) in g. A
    # landing trial usually has more than one: the push-off as the user leaves the
    # box and the landing contact(s). We report the knee angle at every one.
    g0T = accT[:n0].mean(axis=0)
    if IMPACT_LABEL == FEMUR_LABEL:
        acc_imp, q_imp, g0_imp = accF, qF, g0F
    elif IMPACT_LABEL == TIBIA_LABEL:
        acc_imp, q_imp, g0_imp = accT, qT, g0T
    else:
        acc_imp = None
    g_th = float(getattr(pos, "IMPACT_G_THRESH", 3.0))
    jerk_th = float(getattr(pos, "IMPACT_JERK_THRESH", 150.0))
    if acc_imp is None:
        print(f"[LESS] WARNING: impact sensor '{IMPACT_LABEL}' is not one of the two boards "
              f"('{FEMUR_LABEL}', '{TIBIA_LABEL}') - no impacts detected. Set IMPACT_LABEL.")
        lin = np.zeros(len(t)); ic_list = []
    else:
        lin = np.linalg.norm(rotate(q_imp, acc_imp) - g0_imp, axis=1)   # g, impact sensor
        ic_list, _jerk = _detect_impacts(lin, dt, g_th, jerk_th, skip=n0)
    win = max(1, int(0.05 * ori.FS))               # look ~50 ms past onset for the peak g
    impacts = []
    for ic in ic_list:
        peak_i = ic + int(np.argmax(lin[ic:min(len(lin), ic + win)]))
        impacts.append({
            "index": ic, "t": float(t[ic]),        # impact = onset of the spike
            "knee_angle_deg": float(knee_angle[ic]),
            "flexion_deg": float(flexion[ic]), "twist_deg": float(twist[ic]),
            "peak_g": float(lin[peak_i]),
        })

    print(f"[LESS] femur='{FEMUR_LABEL}', tibia='{TIBIA_LABEL}', impact sensor='{IMPACT_LABEL}', "
          f"{len(t)} samples @ {ori.FS:g} Hz, {t[-1]:.1f} s after the boards settled")
    print(f"[LESS] start pose = 0 deg reference | angle between sensors: max "
          f"{knee_angle[i_peak]:.1f} deg at {t[i_peak]:.2f} s, end {knee_angle[-1]:.1f} deg")
    if impacts:
        print(f"[LESS] {len(impacts)} impact(s) on '{IMPACT_LABEL}' | knee angle at each:")
        for nimp, im in enumerate(impacts, 1):
            print(f"[LESS]   impact #{nimp}: {im['t']:.3f} s, {im['peak_g']:.1f} g -> "
                  f"{im['knee_angle_deg']:.1f} deg (flexion {im['flexion_deg']:.1f}, "
                  f"twist {im['twist_deg']:.1f})")
    elif acc_imp is not None:
        print(f"[LESS] no impact above {g_th:g} g or {jerk_th:g} g/s on '{IMPACT_LABEL}'.")
    if frac > TWIST_WARN_FRAC:
        print(f"[LESS] NOTE: ~{frac*100:.0f}% of the peak angle is axial twist about the "
              f"long axis, which drifts without a magnetometer - trust the flexion part more.")

    ic_flag = np.zeros(len(t), dtype=int)
    for ic in ic_list:
        ic_flag[ic] = 1
    out_csv = os.path.join(ANGLE_DIR, f"{stem}_angle.csv")
    pd.DataFrame({
        "time_s": t,
        "femur": FEMUR_LABEL, "tibia": TIBIA_LABEL,
        "knee_angle_deg": knee_angle,          # the quaternion angle between the sensors
        "flexion_deg": flexion,                # reliable (gravity-stabilised)
        "twist_deg": twist,                    # axial twist, drifts without a magnetometer
        "rel_x_deg": rel[:, 0], "rel_y_deg": rel[:, 1], "rel_z_deg": rel[:, 2],
        "lin_accel_g": lin,                    # impact sensor's linear-accel magnitude
        "impact": ic_flag,                     # 1 at each detected impact sample
    }).to_csv(out_csv, index=False, float_format="%.5f")

    _plot(stem, t, knee_angle, flexion, twist, i_peak, impacts, show_plots)
    print(f"Wrote {out_csv} and plot to {ANGLE_DIR}")
    return {"t": t, "knee_angle_deg": knee_angle, "flexion_deg": flexion,
            "twist_deg": twist, "rel_deg": rel, "lin_accel_g": lin, "impacts": impacts,
            "impact_label": IMPACT_LABEL, "femur": FEMUR_LABEL, "tibia": TIBIA_LABEL}


def _plot(stem, t, knee_angle, flexion, twist, i_peak, impacts, show_plots):
    if not show_plots:
        plt.switch_backend("Agg")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)

    ax1.plot(t, knee_angle, color="tab:purple", linewidth=1.6, label="angle between sensors")
    ax1.scatter([t[i_peak]], [knee_angle[i_peak]], c="tab:red", zorder=3,
                label=f"max {knee_angle[i_peak]:.1f} deg")
    for n, im in enumerate(impacts):           # mark + label every detected impact
        ax1.axvline(im["t"], color="k", linestyle="--", linewidth=1, zorder=2,
                    label="impact" if n == 0 else None)
        ax1.annotate(f" #{n+1}: {im['knee_angle_deg']:.0f} deg",
                     (im["t"], im["knee_angle_deg"]), color="k", fontsize=8, va="bottom")
    ax1.set_ylabel("angle (deg)")
    ax1.set_title(f"{stem} - angle between the two sensors (quaternion angle, 0 = start pose)")
    ax1.grid(alpha=.3); ax1.legend(loc="upper left")

    ax2.plot(t, flexion, color="tab:blue", linewidth=1.4, label="flexion (reliable)")
    ax2.plot(t, twist, color="tab:orange", linewidth=1.0, label="axial twist (drifts)")
    for im in impacts:
        ax2.axvline(im["t"], color="k", linestyle="--", linewidth=1, zorder=2)
    ax2.set_xlabel("time (s)"); ax2.set_ylabel("angle (deg)")
    ax2.set_title("split by gravity: flexion is gravity-stabilised; twist has no magnetometer")
    ax2.grid(alpha=.3); ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(ANGLE_DIR, f"{stem}_angle.png"), dpi=120)
    if show_plots:
        plt.show()
    else:
        plt.close("all")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else INPUT_FILE
    if not os.path.isabs(path):
        path = os.path.join(ori.SESSION_DIR, path)
    if not os.path.exists(path):
        sys.exit(f"Could not find {path}\nCheck SESSION_NAME / the path, and that the "
                 f"recording contains both boards.")
    process(path, show_plots=SHOW_PLOTS)


if __name__ == "__main__":
    main()
