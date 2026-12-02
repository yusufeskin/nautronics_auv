#!/usr/bin/env python3
"""Guidance / position control performance from a rosbag, one row per goal.

    ros2 run auv_bringup analyze_guidance_bag.py ~/bags/guidance_test_6
    ros2 run auv_bringup analyze_guidance_bag.py BAG --out DIR --storage mcap

Writes <out>/guidance_summary.txt and <out>/guidance.png (default out:
<bag>/analysis). Record at least:

    /odometry/filtered /controller/reference /guidance/goal /guidance/status
    /axis_demand
    + /odom (Gazebo ground truth, sim only) for the "EKF drift" column

Columns, per goal (a goal ends when the next one arrives or the bag ends):
  dist          3D distance of the planned line [m]
  traj          trajectory duration [s]
  xy max/rms    horizontal |reference - EKF| while the reference is published [m]
  lag           median along-track error: + vehicle behind, - ahead [m]
  z max         max |reference z - EKF z| [m]
  yaw max       max |reference yaw - EKF yaw| [deg]
  over xy/z     how far the vehicle went past the goal after the trajectory
                ended, along the line / vertically [m]
  ARRIVED       ARRIVED status time after the trajectory ended [s] ('-' = never,
                e.g. the goal was replaced mid-move)
  final         goal - EKF averaged over the last 2 s before the next goal
  drift         |EKF - Gazebo| at the end of the goal, xy [m] (sim only)

All errors are against the EKF, i.e. they measure the controller, not the
estimate. The drift column is the estimate's error.

Times are bag receive times: status and goal messages carry no sim stamps.
"""
import argparse
import math
import os

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

TOPICS = ('/odometry/filtered', '/odom', '/controller/reference', '/guidance/goal',
          '/guidance/status')
LABELS = 'abcdefghijklmnopqrstuvwxyz'


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def wrap_deg(a):
    return np.degrees(np.arctan2(np.sin(a), np.cos(a)))


def read_bag(path, storage):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    data = {k: [] for k in TOPICS}
    while reader.has_next():
        topic, raw, t = reader.read_next()
        if topic not in data:
            continue
        msg = deserialize_message(raw, get_message(types[topic]))
        t *= 1e-9
        if topic == '/guidance/status':
            data[topic].append((t, msg.data))
            continue
        # PoseStamped and MotionReference have .pose as a Pose; Odometry nests it.
        pose = msg.pose.pose if hasattr(msg.pose, 'pose') else msg.pose
        p = pose.position
        data[topic].append((t, p.x, p.y, p.z, yaw_of(pose.orientation)))
    return data


def interp(arr, t):
    """x, y, z, unwrapped yaw of a (t, x, y, z, yaw) array at times t."""
    yaw = np.unwrap(arr[:, 4])
    return np.column_stack([np.interp(t, arr[:, 0], arr[:, i]) for i in (1, 2, 3)]
                           + [np.interp(t, arr[:, 0], yaw)])


def analyse(data):
    for k in ('/odometry/filtered', '/controller/reference', '/guidance/goal'):
        if not data[k]:
            raise SystemExit(f'No {k} messages in the bag.')
    t0 = data['/odometry/filtered'][0][0]
    arr = {k: np.array(v, dtype=float) for k, v in data.items() if k != '/guidance/status' and v}
    for a in arr.values():
        a[:, 0] -= t0
    status = [(t - t0, s) for t, s in data['/guidance/status']]
    ek, ref, goals = arr['/odometry/filtered'], arr['/controller/reference'], arr['/guidance/goal']

    truth = None
    if '/odom' in arr:
        # Gazebo pose expressed in the EKF frame, aligned at the bag start.
        gz = arr['/odom']
        g0, e0 = interp(gz, [0.0])[0], interp(ek, [0.0])[0]
        dpsi = e0[3] - g0[3]
        c, s = math.cos(dpsi), math.sin(dpsi)
        dx, dy = gz[:, 1] - g0[0], gz[:, 2] - g0[1]
        truth = gz.copy()
        truth[:, 1] = e0[0] + c * dx - s * dy
        truth[:, 2] = e0[1] + s * dx + c * dy
        truth[:, 4] = gz[:, 4] + dpsi
        # z is absolute in both once depth is fused; leave it as is.

    rows = []
    for i, g in enumerate(goals):
        t_goal = g[0]
        t_next = goals[i + 1, 0] if i + 1 < len(goals) else ek[-1, 0]
        rw = ref[(ref[:, 0] >= t_goal) & (ref[:, 0] < t_next)]
        if len(rw) < 2:
            continue   # goal refused (e.g. controller disabled) or no reference
        e = interp(ek, rw[:, 0])
        trk = np.hypot(rw[:, 1] - e[:, 0], rw[:, 2] - e[:, 1])
        trk_z = np.abs(rw[:, 3] - e[:, 2])
        trk_yaw = np.abs(wrap_deg(rw[:, 4] - e[:, 3]))

        step = np.gradient(rw[:, 1:3], axis=0)
        norm = np.linalg.norm(step, axis=1)
        moving = norm > 1e-4
        along = (np.sum((rw[:, 1:3] - e[:, :2]) * step, axis=1)[moving] / norm[moving]
                 if moving.any() else np.array([np.nan]))

        t_end = rw[-1, 0]
        arrived = [t for t, st in status if t_end - 1.0 <= t < t_next and st == 'ARRIVED']
        t_arr = arrived[0] - t_end if arrived else float('nan')

        tf = np.linspace(max(t_end, t_next - 2.0), t_next, 20)
        ef = interp(ek, tf).mean(axis=0)
        fin_xy = math.hypot(g[1] - ef[0], g[2] - ef[1])
        fin_z = abs(g[3] - ef[2])
        fin_yaw = abs(float(wrap_deg(g[4] - ef[3])))

        start = rw[0, 1:4]
        d_xy = g[1:3] - start[:2]
        l_xy = np.linalg.norm(d_xy)
        after = interp(ek, np.linspace(t_end, t_next, 100))
        over_xy = max(0.0, float(np.max((after[:, :2] - g[1:3]) @ (d_xy / l_xy)))) if l_xy > 0.05 else 0.0
        dz = g[3] - start[2]
        over_z = max(0.0, float(np.max((after[:, 2] - g[3]) * np.sign(dz)))) if abs(dz) > 0.05 else 0.0

        drift = float('nan')
        if truth is not None:
            tr = interp(truth, [t_next])[0]
            drift = math.hypot(tr[0] - ef[0], tr[1] - ef[1])

        rows.append(dict(goal=LABELS[i % len(LABELS)], dist=math.dist(start, g[1:4]),
                         traj=t_end - rw[0, 0], xy_max=trk.max(), xy_rms=math.sqrt((trk ** 2).mean()),
                         lag=float(np.median(along)), z_max=trk_z.max(), yaw_max=trk_yaw.max(),
                         over_xy=over_xy, over_z=over_z, arrived=t_arr, fin_xy=fin_xy,
                         fin_z=fin_z, fin_yaw=fin_yaw, drift=drift))
    return rows, ek, ref, goals, truth


def table(rows):
    def f(v, fmt):
        return '-' if isinstance(v, float) and math.isnan(v) else format(v, fmt)
    head = (f"{'goal':4} {'dist':>5} {'traj':>5} | {'xy max':>6} {'rms':>5} {'lag':>6} {'z max':>5} "
            f"{'yaw max':>7} | {'over xy':>7} {'over z':>6} {'ARRIVED':>7} | {'final xy':>8} {'z':>5} "
            f"{'yaw':>5} | {'drift':>5}")
    units = (f"{'':4} {'m':>5} {'s':>5} | {'m':>6} {'m':>5} {'m':>6} {'m':>5} {'deg':>7} | "
             f"{'m':>7} {'m':>6} {'s':>7} | {'m':>8} {'m':>5} {'deg':>5} | {'m':>5}")
    lines = [head, units]
    for r in rows:
        lines.append(
            f"{r['goal']:4} {r['dist']:5.2f} {r['traj']:5.1f} | {r['xy_max']:6.3f} {r['xy_rms']:5.3f} "
            f"{f(r['lag'], '+6.3f'):>6} {r['z_max']:5.3f} {r['yaw_max']:7.2f} | {r['over_xy']:7.3f} "
            f"{r['over_z']:6.3f} {f(r['arrived'], '7.1f'):>7} | {r['fin_xy']:8.3f} {r['fin_z']:5.3f} "
            f"{r['fin_yaw']:5.2f} | {f(r['drift'], '5.3f'):>5}")
    return '\n'.join(lines)


def plot(path, ek, ref, goals, truth):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    a = ax[0, 0]
    if truth is not None:
        a.plot(truth[:, 1], truth[:, 2], lw=3, alpha=.35, label='Gazebo (truth)')
    a.plot(ek[:, 1], ek[:, 2], label='EKF')
    a.plot(ref[:, 1], ref[:, 2], 'k.', ms=1.5, label='reference')
    for i, g in enumerate(goals):
        a.plot(g[1], g[2], 'r*', ms=12)
        a.annotate(LABELS[i % len(LABELS)], (g[1], g[2]), xytext=(6, 6), textcoords='offset points')
    a.set_aspect('equal')
    a.set_title('x-y (odom)')
    a.set_xlabel('x [m]')
    a.set_ylabel('y [m]')
    a.legend()

    e = interp(ek, ref[:, 0])
    ax[0, 1].plot(ref[:, 0], np.hypot(ref[:, 1] - e[:, 0], ref[:, 2] - e[:, 1]), '.', ms=2)
    ax[0, 1].set_title('Tracking error |reference - EKF| (xy)')
    ax[0, 1].set_ylabel('m')

    ax[1, 0].plot(ek[:, 0], ek[:, 3], label='EKF z')
    if truth is not None:
        ax[1, 0].plot(truth[:, 0], truth[:, 3], lw=3, alpha=.35, label='Gazebo z')
    ax[1, 0].plot(ref[:, 0], ref[:, 3], 'k.', ms=1.5, label='reference z')
    ax[1, 0].set_title('Depth')
    ax[1, 0].set_ylabel('m')
    ax[1, 0].legend()

    ax[1, 1].plot(ek[:, 0], np.degrees(ek[:, 4]), label='EKF yaw')
    ax[1, 1].plot(ref[:, 0], np.degrees(ref[:, 4]), 'k.', ms=1.5, label='reference yaw')
    ax[1, 1].set_title('Yaw')
    ax[1, 1].set_ylabel('deg')
    ax[1, 1].legend()

    for a in ax.flat:
        a.grid(True)
    for a in (ax[0, 1], ax[1, 0], ax[1, 1]):
        a.set_xlabel('t [s]')
        for i, g in enumerate(goals):
            a.axvline(g[0], c='r', ls=':', lw=1)
            a.text(g[0], a.get_ylim()[1], LABELS[i % len(LABELS)], color='r', va='top')
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('bag', help='bag directory')
    parser.add_argument('--out', help='output directory (default: <bag>/analysis)')
    parser.add_argument('--storage', default='sqlite3', help='rosbag2 storage id (sqlite3, mcap)')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()

    rows, ek, ref, goals, truth = analyse(read_bag(args.bag, args.storage))
    out = args.out or os.path.join(args.bag, 'analysis')
    os.makedirs(out, exist_ok=True)
    text = table(rows)
    if truth is None:
        text += '\n(no /odom ground truth in the bag: drift column empty)'
    print(text)
    with open(os.path.join(out, 'guidance_summary.txt'), 'w') as f:
        f.write(text + '\n')
    if not args.no_plot:
        plot(os.path.join(out, 'guidance.png'), ek, ref, goals, truth)
        print('saved', os.path.join(out, 'guidance.png'))


if __name__ == '__main__':
    main()
