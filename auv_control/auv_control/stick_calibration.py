#!/usr/bin/env python3
"""Measure the ALT_HOLD stick -> steady velocity curve for surge, sway and heave.

For each axis and each PWM offset it holds the stick for hold_time, averages
the EKF body velocity over the last measure_time, then centres the stick for
rest_time. Every offset is driven +, then -, so the vehicle ends near where
it started. The result feeds the controller's feedforward table.

Run with position_controller and rc_output DISABLED (or not running): this
node publishes pwm_router itself. ArduSub must be armed in ALT_HOLD at depth.

  ros2 run auv_control stick_calibration --ros-args -p use_sim_time:=true \
      -p out:=$HOME/bags/stick_calibration.csv

Channels are raw ArduSub: ch5 > 1500 forward, ch6 > 1500 right, ch3 > 1500
up. Velocities are reported FLU (sway + left, heave + up), as the EKF
publishes them.

Heave (ch3 is a climb-rate demand) has room for only a few metres, so run it
on its own, starting at about 1.5 m depth, with short holds:

  ros2 run auv_control stick_calibration --ros-args -p use_sim_time:=true \
      -p "axes:=[heave]" -p "offsets_us:=[44, 48, 56, 72, 104]" \
      -p hold_time:=4.0 -p measure_time:=1.5 -p rest_time:=3.0 \
      -p out:=$HOME/bags/stick_calibration_heave.csv

Heave goes down first, then up, so it ends near where it started. Offsets are
raw microseconds from 1500 and include ArduSub's throttle deadzone
(heave_deadzone_us); the reported stick is what rc_output would send for that
PWM, i.e. measured outside the deadzone. A heave step stops early if it would
take the vehicle further past z_min (down) or z_max (up).
"""
import csv
import math
import os

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import UInt16MultiArray

NEUTRAL = 1500
CHANNEL = {'heave': 2, 'surge': 4, 'sway': 5}   # index into [ch1..ch6]


class StickCalibration(Node):
    def __init__(self):
        super().__init__('stick_calibration')
        self.declare_parameter('axes', ['surge', 'sway'])
        self.declare_parameter('offsets_us', [20, 40, 60, 80, 120, 160])
        self.declare_parameter('pwm_range', 400)
        self.declare_parameter('heave_deadzone_us', 40)   # same as rc_output
        self.declare_parameter('z_max', -0.25)   # [m] odom z; heave stops above this
        self.declare_parameter('z_min', -3.0)    # [m] and below this
        self.declare_parameter('hold_time', 7.0)
        self.declare_parameter('measure_time', 3.0)
        self.declare_parameter('rest_time', 4.0)
        self.declare_parameter('odom_topic', '/odometry/filtered')
        self.declare_parameter('out', os.path.expanduser('~/bags/stick_calibration.csv'))
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.pwm_range = g('pwm_range')
        self.heave_dz = g('heave_deadzone_us')
        self.z_max, self.z_min = g('z_max'), g('z_min')
        self.hold, self.measure, self.rest = g('hold_time'), g('measure_time'), g('rest_time')
        self.out = g('out')

        # Step list: (axis, signed offset). Rest between every step. Heave
        # goes down first so the first step cannot hit the surface.
        self.steps = [(a, s * o) for a in g('axes') for o in g('offsets_us')
                      for s in ((-1, 1) if a == 'heave' else (1, -1))]
        self.i = -1
        self.phase = 'rest'
        self.phase_start = None
        self.samples = []
        self.results = []
        self.odom = None
        self.odom_time = None
        self.done = False

        self.pub = self.create_publisher(UInt16MultiArray, 'pwm_router', 10)
        self.create_subscription(Odometry, g('odom_topic'), self.odom_cb, 10)
        self.timer = self.create_timer(0.05, self.tick)
        total = len(self.steps) * (self.hold + self.rest)
        self.get_logger().info(f'{len(self.steps)} steps, about {total / 60:.1f} min. '
                               'Waiting for odometry...')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def odom_cb(self, msg):
        self.odom = msg
        self.odom_time = self.now()

    def send(self, axis=None, offset=0):
        ch = [NEUTRAL] * 6
        if axis is not None:
            ch[CHANNEL[axis]] = NEUTRAL + offset
        self.pub.publish(UInt16MultiArray(data=ch))

    def tick(self):
        now = self.now()
        if self.odom_time is None or now - self.odom_time > 0.5:
            self.send()
            if self.phase_start is not None:
                self.get_logger().warn('Odometry stale - sticks centred.', throttle_duration_sec=2.0)
            return
        if self.phase_start is None:
            self.phase_start = now
            self.get_logger().info('Odometry OK, starting.')
        t = now - self.phase_start

        if self.phase == 'rest':
            self.send()
            if t >= self.rest:
                self.i += 1
                if self.i >= len(self.steps):
                    self.finish()
                    return
                self.phase, self.phase_start, self.samples = 'hold', now, []
            return

        axis, offset = self.steps[self.i]
        self.send(axis, offset)
        v = self.odom.twist.twist.linear
        if t >= self.hold - self.measure:
            # (along the commanded axis, across it)
            if axis == 'surge':
                self.samples.append((v.x, v.y))
            elif axis == 'sway':
                self.samples.append((v.y, v.x))
            else:
                self.samples.append((v.z, math.hypot(v.x, v.y)))
        z = self.odom.pose.pose.position.z
        # Stop a heave step only if it pushes further past a depth limit, so
        # the next step in the opposite direction can bring the vehicle back.
        cut = axis == 'heave' and ((offset < 0 and z < self.z_min) or (offset > 0 and z > self.z_max))
        if t >= self.hold or cut:
            self.phase, self.phase_start = 'rest', now
            if cut:
                self.get_logger().warn(f'heave {offset:+d} us: depth limit reached at z={z:.2f}, '
                                       f'step cut at {t:.1f} s.')
            if not self.samples:
                self.get_logger().warn('No samples in the measure window; step skipped.')
                return
            n = len(self.samples)
            along = sum(s[0] for s in self.samples) / n
            cross = sum(s[1] for s in self.samples) / n
            std = math.sqrt(sum((s[0] - along) ** 2 for s in self.samples) / n)
            u = self.stick_of(axis, offset)
            self.results.append(dict(axis=axis, offset_us=offset, stick=u, v_along=along,
                                     v_std=std, v_cross=cross, n=n, cut=cut))
            self.get_logger().info(f'{axis:5} {offset:+4d} us (stick {u:+.3f}): '
                                   f'v={along:+.3f} m/s (std {std:.3f}, cross {cross:+.3f})'
                                   + (' CUT' if cut else ''))

    def stick_of(self, axis, offset):
        """The stick value rc_output sends to produce this PWM offset."""
        dz = self.heave_dz if axis == 'heave' else 0
        mag = max(abs(offset) - dz, 0) / (self.pwm_range - dz)
        return math.copysign(mag, offset)

    def finish(self):
        self.send()
        self.timer.cancel()
        os.makedirs(os.path.dirname(self.out) or '.', exist_ok=True)
        with open(self.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(self.results[0]))
            w.writeheader()
            w.writerows(self.results)
        if not self.results:
            self.get_logger().error('No results to save.')
            self.done = True
            return
        lines = ['axis   us    stick   v[m/s]  m/s per stick']
        for r in self.results:
            gain = r['v_along'] / r['stick'] if r['stick'] else float('nan')
            lines.append(f"{r['axis']:5} {r['offset_us']:+4d}  {r['stick']:+.3f}  "
                         f"{r['v_along']:+.3f}  {gain:6.2f}" + ('  CUT' if r['cut'] else ''))
        self.get_logger().info('Done. Saved ' + self.out + '\n' + '\n'.join(lines))
        self.done = True


def main(args=None):
    rclpy.init(args=args)
    node = StickCalibration()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.pub.publish(UInt16MultiArray(data=[0] * 6))   # release override
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
