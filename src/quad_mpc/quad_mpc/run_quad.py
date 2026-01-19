import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32MultiArray

import numpy as np
import mujoco
import os
import jax

from dataclasses import dataclass
from typing import Dict
from enum import Enum, auto

import quad_mpc.mpx.mpx.utils.mpc_wrapper as mpc_wrapper
import quad_mpc.mpx.mpx.config.config_go2 as config


# -----------------------------
# JAX config
# -----------------------------
jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)


# -----------------------------
# Utilities
# -----------------------------
@dataclass(frozen=True)
class JointLimits:
    q_min: float
    q_max: float
    dq_max: float
    tau_max: float


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def clamp_abs(x: float, a: float) -> float:
    return clamp(x, -a, a)


def rate_limit(x_des: float, x_prev: float, rate_max: float, dt: float) -> float:
    """Limits |x_des - x_prev| <= rate_max * dt."""
    if dt <= 0:
        return x_des
    step = rate_max * dt
    dx = x_des - x_prev
    if dx > step:
        return x_prev + step
    if dx < -step:
        return x_prev - step
    return x_des


def normalize_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return q
    return q / n


class Mode(Enum):
    WARMUP = auto()
    STANDUP = auto()
    HOLD = auto()     # hold stand pose for a fixed time
    MPC = auto()


# -----------------------------
# Node
# -----------------------------
class RunQuad(Node):
    def __init__(self):
        super().__init__('quad_mpc')

        # Subscriptions / publications
        self.create_subscription(Odometry, '/vicon/odom', self.odom_callback, 1)
        self.create_subscription(JointState, '/go2/lowstate/joint_states', self.joint_state_callback, 10)
        self.create_subscription(Int32MultiArray, '/go2/lowstate/foot_force', self.foot_force_callback, 10)
        self.joint_cmd_pub = self.create_publisher(JointState, '/cmd_joints', 10)

        # Latest messages
        self.current_odom = None
        self.current_joint_state = None
        self.current_foot_force = None

        # Timer
        self.create_timer(config.dt, self.run)

        # MuJoCo model
        self.model = mujoco.MjModel.from_xml_path(config.model_path)

        # Map motor index -> MuJoCo joint name
        self.MOTOR_TO_MJ = {
            0: "FR_hip_joint",   1: "FR_thigh_joint",  2: "FR_calf_joint",
            3: "FL_hip_joint",   4: "FL_thigh_joint",  5: "FL_calf_joint",
            6: "RR_hip_joint",   7: "RR_thigh_joint",  8: "RR_calf_joint",
            9: "RL_hip_joint",  10: "RL_thigh_joint", 11: "RL_calf_joint",
        }

        # Foot-force indices (your mapping)
        self.FOOT_TO_MJ = {"FL": 0, "FR": 1, "RL": 2, "RR": 3}
        self.contact_joint_order = ['FL', 'FR', 'RL', 'RR']

        # Joint limits
        self.LIM_HIP   = JointLimits(q_min=-0.75, q_max=+0.75, dq_max=12.0, tau_max=25.0)
        self.LIM_THIGH = JointLimits(q_min=-3.35, q_max=+1.45, dq_max=15.0, tau_max=25.0)
        self.LIM_CALF  = JointLimits(q_min=-2.60, q_max=-0.95, dq_max=15.0, tau_max=25.0)

        # MuJoCo addresses
        self._mj_qpos_adr: Dict[str, int] = {}
        self._mj_dof_adr: Dict[str, int] = {}
        self._build_mujoco_joint_address_maps()

        # MPC wrapper
        self.mpc = mpc_wrapper.MPCControllerWrapper(config)

        # Warmup flag (compile)
        self.first = True

        # Logging
        self.log_dir = "/home/jeff/logs"
        os.makedirs(self.log_dir, exist_ok=True)

        # Save each X to its own file (NEW)
        self.X_dir = os.path.join(self.log_dir, "X")
        os.makedirs(self.X_dir, exist_ok=True)
        self.X_iter = 0

        self.counter = 0

        # -----------------------------
        # Mode machine + standup routine
        # -----------------------------
        self.mode = Mode.WARMUP

        # Standup routine parameters
        self.standup_duration = 3.0   # seconds to ramp to stand pose
        self.standup_hold = 0.5       # seconds hold at final pose (inside standup)

        self.standup_start_time = None
        self.q_stand_start = None
        self.q_prev_cmd = None

        # hold standing for 5 seconds BEFORE starting MPC
        self.hold_duration = 5.0
        self.hold_start_time = None

        # Target stand pose (motor_0..motor_11)
        self.q_stand = np.array([
            0.0,  0.8, -1.6,   # FR
            0.0,  0.8, -1.6,   # FL
            0.0,  0.8, -1.6,   # RR
            0.0,  0.8, -1.6,   # RL
        ], dtype=np.float64)

        # Conservative output limits during standup/hold
        self.stand_tau_max = 8.0      # Nm feedforward cap
        self.stand_dq_max = 2.0       # rad/s cap
        self.stand_rate_q = 0.8       # rad/s per-joint position rate limit

        # MPC publish/hold behavior
        self.mpc_hold_duration = 2.0        # seconds to hold/re-publish last MPC command
        self._mpc_hold_start_time = None    # start time of current hold window
        self._last_mpc_q = None
        self._last_mpc_dq = None
        self._last_mpc_tau = None

        self.get_logger().info("RunQuad initialized. Starting in WARMUP mode.")

    # -----------------------------
    # Helpers
    # -----------------------------
    def _limits_for_motor(self, motor_idx: int) -> JointLimits:
        j = motor_idx % 3
        if j == 0:
            return self.LIM_HIP
        elif j == 1:
            return self.LIM_THIGH
        else:
            return self.LIM_CALF

    def _build_mujoco_joint_address_maps(self):
        for mj_joint_name in self.MOTOR_TO_MJ.values():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, mj_joint_name)
            if jid < 0:
                sample = []
                for j in range(min(self.model.njnt, 30)):
                    nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
                    if nm:
                        sample.append(nm)
                raise RuntimeError(
                    f"MuJoCo joint '{mj_joint_name}' not found in model. "
                    f"Update MOTOR_TO_MJ names to match your XML. "
                    f"Sample MJCF joints: {sample}"
                )
            self._mj_qpos_adr[mj_joint_name] = int(self.model.jnt_qposadr[jid])
            self._mj_dof_adr[mj_joint_name] = int(self.model.jnt_dofadr[jid])

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def get_motor_q_dq(self):
        """Return (q12, dq12) from current_joint_state motor_0..motor_11, or (None,None)."""
        if self.current_joint_state is None:
            return None, None
        js = self.current_joint_state

        name_to_pos = {n: float(js.position[i]) for i, n in enumerate(js.name) if i < len(js.position)}
        name_to_vel = {n: float(js.velocity[i]) for i, n in enumerate(js.name) if i < len(js.velocity)}

        q = np.zeros(12, dtype=np.float64)
        dq = np.zeros(12, dtype=np.float64)
        for i in range(12):
            m = f"motor_{i}"
            q[i] = name_to_pos.get(m, 0.0)
            dq[i] = name_to_vel.get(m, 0.0)
        return q, dq

    def publish_joint_cmd(self, q_des_12, dq_des_12, tau_ff_12, use_stand_limits: bool = False):
        """
        Publish JointState to /cmd_joints.
        If use_stand_limits=True, caps dq/tau further using standup conservative limits.
        """
        joint_cmd = JointState()
        joint_cmd.name = [f"motor_{i}" for i in range(12)]
        joint_cmd.position = []
        joint_cmd.velocity = []
        joint_cmd.effort = []

        q_des_12 = np.asarray(q_des_12, dtype=np.float64).reshape(12)
        dq_des_12 = np.asarray(dq_des_12, dtype=np.float64).reshape(12)
        tau_ff_12 = np.asarray(tau_ff_12, dtype=np.float64).reshape(12)

        for i in range(12):
            lim = self._limits_for_motor(i)

            q_des = clamp(float(q_des_12[i]), lim.q_min, lim.q_max)

            dq_cap = lim.dq_max
            tau_cap = lim.tau_max
            if use_stand_limits:
                dq_cap = min(dq_cap, self.stand_dq_max)
                tau_cap = min(tau_cap, self.stand_tau_max)

            dq_des = clamp_abs(float(dq_des_12[i]), dq_cap)
            tau_ff = clamp_abs(float(tau_ff_12[i]), tau_cap)

            joint_cmd.position.append(q_des)
            joint_cmd.velocity.append(dq_des)
            joint_cmd.effort.append(tau_ff)

        self.joint_cmd_pub.publish(joint_cmd)

    def publish_mpc_cmd(self, qs, dqs, taus):
        qs   = np.asarray(qs,   dtype=np.float64).reshape(12)
        dqs  = np.asarray(dqs,  dtype=np.float64).reshape(12)
        taus = np.asarray(taus, dtype=np.float64).reshape(12)

        joint_cmd = JointState()
        joint_cmd.name = [f"motor_{i}" for i in range(12)]
        joint_cmd.position = []
        joint_cmd.velocity = []
        joint_cmd.effort = []

        for i in range(12):
            lim = self._limits_for_motor(i)
            q_des = clamp(float(qs[i]), lim.q_min, lim.q_max)
            dq_i  = clamp_abs(float(dqs[i]),  lim.dq_max)
            tau_i = clamp_abs(float(taus[i]), lim.tau_max)
            joint_cmd.position.append(q_des)
            joint_cmd.velocity.append(dq_i)
            joint_cmd.effort.append(tau_i)

        self.joint_cmd_pub.publish(joint_cmd)

    # -----------------------------
    # Callbacks
    # -----------------------------
    def odom_callback(self, odom_msg: Odometry):
        self.current_odom = odom_msg

    def joint_state_callback(self, msg: JointState):
        self.current_joint_state = msg

    def foot_force_callback(self, msg: Int32MultiArray):
        self.current_foot_force = msg

    # -----------------------------
    # State construction for MPC
    # -----------------------------
    def get_state(self):
        if self.current_odom is None or self.current_joint_state is None or self.current_foot_force is None:
            return None, None, None

        odom = self.current_odom
        js = self.current_joint_state

        qpos = np.zeros(self.model.nq)
        qvel = np.zeros(self.model.nv)

        # Base position/orientation
        p = odom.pose.pose.position
        q = odom.pose.pose.orientation

        qpos[0] = p.x
        qpos[1] = p.y
        qpos[2] = p.z

        q_wxyz = normalize_quat_wxyz(np.array([q.w, q.x, q.y, q.z], dtype=np.float64))
        qpos[3:7] = q_wxyz

        # Base twist
        tw = odom.twist.twist
        qvel[0] = tw.linear.x
        qvel[1] = tw.linear.y
        qvel[2] = tw.linear.z
        qvel[3] = tw.angular.x
        qvel[4] = tw.angular.y
        qvel[5] = tw.angular.z

        # Motor joint positions/velocities
        name_to_pos: Dict[str, float] = {}
        for i, name in enumerate(js.name):
            if i < len(js.position):
                name_to_pos[name] = float(js.position[i])

        name_to_vel: Dict[str, float] = {}
        for i, name in enumerate(js.name):
            if i < len(js.velocity):
                name_to_vel[name] = float(js.velocity[i])

        for midx, mj_joint_name in self.MOTOR_TO_MJ.items():
            mname = f"motor_{midx}"
            qj = float(name_to_pos.get(mname, 0.0))
            dqj = float(name_to_vel.get(mname, 0.0))

            qpos[self._mj_qpos_adr[mj_joint_name]] = qj
            qvel[self._mj_dof_adr[mj_joint_name]] = dqj

        # Contact from foot force
        contact = np.zeros(4, dtype=np.float64)
        contact_forces = self.current_foot_force.data

        if len(contact_forces) < 4:
            return None, None, None

        for i in range(4):
            foot_idx = self.FOOT_TO_MJ[self.contact_joint_order[i]]
            contact[i] = 1.0 if (contact_forces[foot_idx] > 14) else 0.0

        return qpos, qvel, contact

    # -----------------------------
    # Standup routine
    # -----------------------------
    def standup_step(self) -> bool:
        """
        Returns True when standup is complete, False otherwise.
        Publishes a slow ramp from current pose to self.q_stand.
        """
        if self.standup_start_time is None:
            q0, _ = self.get_motor_q_dq()
            if q0 is None:
                self.get_logger().info("Standup: waiting for joint state...")
                return False

            self.standup_start_time = self.now_s()
            self.q_stand_start = q0.copy()
            self.q_prev_cmd = q0.copy()
            self.get_logger().info("Standup: initialized ramp.")

        t = self.now_s() - self.standup_start_time

        if self.standup_duration <= 1e-6:
            alpha = 1.0
        else:
            alpha = float(np.clip(t / self.standup_duration, 0.0, 1.0))

        alpha_s = alpha * alpha * (3.0 - 2.0 * alpha)
        q_des = (1.0 - alpha_s) * self.q_stand_start + alpha_s * self.q_stand

        dt = float(config.dt)
        q_cmd = np.zeros(12, dtype=np.float64)
        for i in range(12):
            q_cmd[i] = rate_limit(float(q_des[i]), float(self.q_prev_cmd[i]), self.stand_rate_q, dt)
        self.q_prev_cmd = q_cmd.copy()

        dq_cmd = np.zeros(12, dtype=np.float64)
        tau_ff = np.zeros(12, dtype=np.float64)

        self.publish_joint_cmd(q_cmd, dq_cmd, tau_ff, use_stand_limits=True)

        if t >= (self.standup_duration + self.standup_hold):
            return True
        return False

    def reset_standup(self):
        self.standup_start_time = None
        self.q_stand_start = None
        self.q_prev_cmd = None

    def reset_hold(self):
        self.hold_start_time = None

    # -----------------------------
    # Main loop
    # -----------------------------
    def run(self):
        qpos, qvel, contact = self.get_state()
        if qpos is None or qvel is None or contact is None:
            self.get_logger().info("None values, skipping")
            return

        # MPC input
        ref_base_lin_vel = np.array([0., 0., 0.], dtype=np.float64)
        ref_base_ang_vel = np.array([0., 0., 0.], dtype=np.float64)
        u_in = np.array([
            ref_base_lin_vel[0], ref_base_lin_vel[1], ref_base_lin_vel[2],
            ref_base_ang_vel[0], ref_base_ang_vel[1], ref_base_ang_vel[2],
            config.robot_height
        ], dtype=np.float64)

        # Optional: stop after N MPC solves
        if self.counter >= 5:
            return

        # MODE: WARMUP (compile)
        if self.mode == Mode.WARMUP:
            taus, qs, dqs, X = self.mpc.run(qpos, qvel, u_in, contact)

            if self.first:
                self.first = False
                self.mode = Mode.STANDUP
                self.reset_standup()
                self.reset_hold()
                self.get_logger().info("Warmup done. Entering STANDUP routine.")
                return

            self.mode = Mode.STANDUP
            self.reset_standup()
            self.reset_hold()
            return

        # MODE: STANDUP
        if self.mode == Mode.STANDUP:
            done = self.standup_step()
            if done:
                self.mode = Mode.HOLD
                self.reset_hold()
                self.get_logger().info("Standup complete. Holding stand pose for 5 seconds.")
            return

        # MODE: HOLD
        if self.mode == Mode.HOLD:
            if self.hold_start_time is None:
                self.hold_start_time = self.now_s()

            q_cmd = self.q_prev_cmd if self.q_prev_cmd is not None else self.q_stand
            dq_cmd = np.zeros(12, dtype=np.float64)
            tau_ff = np.zeros(12, dtype=np.float64)
            self.publish_joint_cmd(q_cmd, dq_cmd, tau_ff, use_stand_limits=True)

            if (self.now_s() - self.hold_start_time) >= self.hold_duration:
                self.mode = Mode.MPC
                self.get_logger().info("Hold complete. Starting MPC.")
            return

        # MODE: MPC
        if self.mode == Mode.MPC:
            now = self.now_s()

            # During hold window, re-publish last command
            if (self._mpc_hold_start_time is not None) and ((now - self._mpc_hold_start_time) < self.mpc_hold_duration):
                if self._last_mpc_q is not None:
                    self.publish_mpc_cmd(self._last_mpc_q, self._last_mpc_dq, self._last_mpc_tau)
                return

            # Compute new MPC command
            taus, qs, dqs, X = self.mpc.run(qpos, qvel, u_in, contact)

            # Save X to its own file (NEW)
            X_path = os.path.join(self.X_dir, f"X_{self.X_iter:05d}.npy")
            np.save(X_path, np.asarray(X))
            self.X_iter += 1

            self._last_mpc_tau = np.asarray(taus, dtype=np.float64).reshape(12)
            self._last_mpc_q   = np.asarray(qs,   dtype=np.float64).reshape(12)
            self._last_mpc_dq  = np.asarray(dqs,  dtype=np.float64).reshape(12)

            self.publish_mpc_cmd(self._last_mpc_q, self._last_mpc_dq, self._last_mpc_tau)

            self._mpc_hold_start_time = now
            self.counter += 1
            return


def main(args=None):
    rclpy.init(args=args)
    node = RunQuad()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
