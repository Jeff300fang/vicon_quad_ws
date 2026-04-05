import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32MultiArray
from quad_msgs.msg import MPCPlan
import numpy as np
import mujoco
import os
import jax
import jax.numpy as jnp

from dataclasses import dataclass
from typing import Dict, Callable
from enum import Enum, auto

import quad_mpc_constrained.mpx.mpx.utils.mpc_wrapper as mpc_wrapper
import quad_mpc_constrained.mpx.mpx.config.config_go2 as config
from quad_mpc_constrained.mpx.mpx.primal_dual_ilqr.primal_dual_ilqr.admm_tvlqr import ADMMConfig
from quad_mpc_constrained.mpx.mpx.primal_dual_ilqr.primal_dual_ilqr.optimizers import SQPConfig
from quad_mpc_constrained.mpx.mpx.primal_dual_ilqr.primal_dual_ilqr.fast_sls import SLSConfig

# NEW: your custom command messages
from quad_msgs.msg import JointCommand, JointCommandArray
import time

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
    HOLD = auto()
    MPC = auto()


class RunQuadConstrained(Node):
    def __init__(self):
        super().__init__('quad_mpc_constrained')

        # Subscriptions
        self.create_subscription(Odometry, '/vicon/odom', self.odom_callback, 1)
        self.create_subscription(JointState, '/go2/lowstate/joint_states', self.joint_state_callback, 10)
        self.create_subscription(Int32MultiArray, '/go2/lowstate/foot_force', self.foot_force_callback, 10)

        # Publisher (CHANGED)
        self.joint_cmd_pub = self.create_publisher(JointCommandArray, '/cmd_joints', 10)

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

        self.MJ_TO_UNITREE = {
            0: 3, # FL 
            1: 4,
            2: 5,
            3: 0, # FR
            4: 1,
            5: 2,
            6: 9, # BL
            7: 10,
            8: 11,
            9: 6, # BR
            10: 7,
            11: 8,
        }

        # Foot-force indices (your mapping)
        self.FOOT_TO_MJ = {"FL": 1, "FR": 0, "RL": 3, "RR": 2}
        self.contact_joint_order = ['FL', 'FR', 'RL', 'RR']

        # -----------------------------
        # Contact hysteresis (Schmitt trigger)
        # -----------------------------
        self.contact_on_force_N = 25.0   # rising threshold: declare contact
        self.contact_off_force_N = 10.0  # falling threshold: declare no-contact
        # persistent contact state in MPC order: [FL, FR, RL, RR]
        self._contact_state = np.zeros(4, dtype=np.float64)

        # NEW (minimal): debounce counters to avoid 1-frame flicker
        self._contact_on_count = np.zeros(4, dtype=np.int32)
        self._contact_off_count = np.zeros(4, dtype=np.int32)
        self.contact_on_confirm_steps = 2   # require N consecutive frames above ON threshold
        self.contact_off_confirm_steps = 3  # require N consecutive frames below OFF threshold

        # NEW (minimal adaptive): bias estimate per foot, learned when NOT in contact
        # This compensates sensor offsets / drift so your thresholds "move" with the baseline.
        self._contact_bias = np.zeros(4, dtype=np.float64)
        self.bias_alpha = 0.01  # slow adaptation rate (per tick); lower = slower

        tau_max = 15.0
        self.LIM_HIP   = JointLimits(q_min=-0.75, q_max=+0.75, dq_max=12.0, tau_max=tau_max)
        self.LIM_THIGH = JointLimits(q_min=-3.35, q_max=+1.45, dq_max=15.0, tau_max=tau_max)
        self.LIM_CALF  = JointLimits(q_min=-2.60, q_max=-0.95, dq_max=15.0, tau_max=tau_max)

        # MuJoCo addresses
        self._mj_qpos_adr: Dict[str, int] = {}
        self._mj_dof_adr: Dict[str, int] = {}
        self._build_mujoco_joint_address_maps()

        self.plan_pub = self.create_publisher(MPCPlan, "/mpc_plan", 1)
        self.plan_seq = 0

        admm_config = ADMMConfig(
                eps_abs=1e-2,
                eps_rel=1e-2,
                condense_block_size=5,
                rho_max=1e5
            )
        sls_config = SLSConfig(
            max_sls_iterations = 2,
            sls_primal_tol = 1e-1,
            enable_fastsls=True,
        )
        sqp_config = SQPConfig(
            max_sqp_iterations=1
        )
        inital_state = jnp.concatenate([config.p0, config.quat0,config.q0, jnp.zeros(6+config.n_joints),config.p_legs0,jnp.zeros(3*config.n_contact)])
        X_in = jnp.tile(inital_state, (config.N + 1, 1))
        U_in = jnp.tile(config.u_ref, (config.N, 1))

        def make_state_box_constraints(
            x_min: jnp.ndarray,
            x_max: jnp.ndarray,
        ) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
            """
            Enforce box constraints only on x[0] and x[1]:
            x[:2] - x_max[:2] <= 0
            x_min[:2] - x[:2] <= 0
            """
            x_min = jnp.asarray(x_min)
            x_max = jnp.asarray(x_max)

            def constraints(x: jnp.ndarray, u: jnp.ndarray, t: jnp.ndarray) -> jnp.ndarray:
                x_xy = x[:2]
                return jnp.concatenate(
                    [x_xy - x_max[:2], x_min[:2] - x_xy],
                    axis=0,
                )

            return constraints

        def make_constant_disturbance(
            n: int,
            alpha: float,
        ) -> Callable[[jnp.ndarray], jnp.ndarray]:
            """
            Returns a constant disturbance E with shape (T, n, nc),
            where E[t] = alpha * I for all t.
            """
            def disturbance(X_prefix: jnp.ndarray) -> jnp.ndarray:
                T = X_prefix.shape[0]

                diag = jnp.zeros(n, dtype=X_prefix.dtype)
                diag = diag.at[:2].set(alpha)   # first two entries = alpha

                E0 = jnp.diag(diag)              # (n, n)
                return jnp.broadcast_to(E0, (T, n, n))

            return disturbance
        E_mag = 0.1
        alpha_sim = E_mag * config.dt
        disturbance = make_constant_disturbance(n=config.n, alpha=alpha_sim)

        x_max = jnp.array([15.0, 15.0])
        x_min = -x_max

        state_box_constraints = make_state_box_constraints(x_min, x_max)
        num_constraints = 5
        obstacles = jnp.array([[1.2, -0.4, 0.6]])
        # obstacles = jnp.array([])
        # MPC wrapper
        self.mpc = mpc_wrapper.MPCControllerWrapper(
            config,
            sls_config, sqp_config, admm_config,
            state_box_constraints, obstacles, num_constraints,
            disturbance,
            X_in, U_in)

        # Warmup
        self.first = True

        # Logging
        self.log_dir = "/home/jeff/logs"
        os.makedirs(self.log_dir, exist_ok=True)
        self.X_dir = os.path.join(self.log_dir, "X3")
        os.makedirs(self.X_dir, exist_ok=True)
        # NEW: directory for U
        self.U_dir = os.path.join(self.log_dir, "U3")
        os.makedirs(self.U_dir, exist_ok=True)

        self.X_iter = 0
        self.U_iter = 0
        self.counter = 0

        # Mode machine
        self.mode = Mode.WARMUP

        # Standup parameters
        self.standup_duration = 5.0
        self.standup_hold = 0.5
        self.standup_start_time = None
        self.q_stand_start = None
        self.q_prev_cmd = None

        self.hold_duration = 5.0
        self.hold_start_time = None

        self.q_stand = np.array([
            0.0,  0.8, -1.6,
            0.0,  0.8, -1.6,
            0.0,  0.8, -1.6,
            0.0,  0.8, -1.6,
        ], dtype=np.float64)

        # Conservative limits
        self.stand_tau_max = 25.0
        self.stand_dq_max = 2.0
        self.stand_rate_q = 0.8

        # EXPLICIT GAINS (NEW)
        # Standup/Hold gains (position-dominant)
        self.stand_kp = 60.0
        self.stand_kd = 5.0

        # MPC torque-dominant gains (low impedance)
        # Start with small Kp and modest damping; adjust on hardware.
        self.mpc_kp = 35.0
        self.mpc_kd = 4.0

        # MPC re-publish/hold behavior
        self.mpc_hold_duration = 0.005
        self.max_mpc_iterations = 200
        self._mpc_hold_start_time = None
        self._last_mpc_q = None
        self._last_mpc_dq = None
        self._last_mpc_tau = None

        # Choose MPC publish mode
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

    def publish_plan(self, X: np.ndarray, U: np.ndarray, K: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        U = np.asarray(U, dtype=np.float32)
        K = np.asarray(K, dtype=np.float32)

        N = U.shape[0]
        nx = X.shape[1]
        nu = U.shape[1]

        if X.shape != (N + 1, nx):
            raise ValueError(f"X shape {X.shape} inconsistent with U shape {U.shape}")
        if K.shape != (N, nu, nx):
            raise ValueError(f"K shape {K.shape} expected {(N, nu, nx)}")

        msg = MPCPlan()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.dt = float(config.dt)
        msg.n = int(N)
        msg.nx = int(nx)
        msg.nu = int(nu)

        msg.x = X.reshape(-1).tolist()
        msg.u = U.reshape(-1).tolist()
        msg.k = K.reshape(-1).tolist()

        self.plan_pub.publish(msg)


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

    # -----------------------------
    # Minimal robust contact update (hysteresis + debounce + bias adaptation)
    # -----------------------------
    def update_contact_state(self, forces_raw: np.ndarray) -> np.ndarray:
        """
        Minimal robust contact:
          - per-foot Schmitt trigger using (on/off) thresholds
          - debounce via consecutive-frame confirmation
          - adaptive per-foot bias (estimated when NOT in contact) so thresholds track drift/offset

        Returns contact in MPC order [FL, FR, RL, RR] as float {0,1}.
        """
        forces_raw = np.asarray(forces_raw, dtype=np.float64).reshape(-1)

        # Map msg.data -> MPC order [FL, FR, RL, RR]
        f = np.zeros(4, dtype=np.float64)
        for i in range(4):
            foot_idx = self.FOOT_TO_MJ[self.contact_joint_order[i]]
            f[i] = float(forces_raw[foot_idx])

        # Adapt bias only when currently NOT in contact (so stance doesn't drag the baseline up)
        for i in range(4):
            if self._contact_state[i] < 0.5:
                self._contact_bias[i] += self.bias_alpha * (f[i] - self._contact_bias[i])

        # Effective thresholds = fixed thresholds + learned bias
        on_thr = self.contact_on_force_N + self._contact_bias
        off_thr = self.contact_off_force_N + self._contact_bias

        for i in range(4):
            if self._contact_state[i] < 0.5:
                # currently OFF: require ON threshold for a few frames
                if f[i] >= on_thr[i]:
                    self._contact_on_count[i] += 1
                else:
                    self._contact_on_count[i] = 0

                if self._contact_on_count[i] >= self.contact_on_confirm_steps:
                    self._contact_state[i] = 1.0
                    self._contact_on_count[i] = 0
                    self._contact_off_count[i] = 0
            else:
                # currently ON: require OFF threshold for a few frames
                if f[i] <= off_thr[i]:
                    self._contact_off_count[i] += 1
                else:
                    self._contact_off_count[i] = 0

                if self._contact_off_count[i] >= self.contact_off_confirm_steps:
                    self._contact_state[i] = 0.0
                    self._contact_off_count[i] = 0
                    self._contact_on_count[i] = 0

        return self._contact_state.copy()

    # -----------------------------
    # NEW publisher: JointCommandArray
    # -----------------------------
    def publish_joint_command_array(
        self,
        q_des_12: np.ndarray,
        dq_des_12: np.ndarray,
        tau_12: np.ndarray,
        kp_12: np.ndarray,
        kd_12: np.ndarray,
        use_stand_limits: bool = False,
    ):
        """
        Publish quad_msgs/JointCommandArray with fixed ordering motor_0..motor_11.
        """
        q_des_12 = np.asarray(q_des_12, dtype=np.float64).reshape(12)
        dq_des_12 = np.asarray(dq_des_12, dtype=np.float64).reshape(12)
        dq_des_12 = np.zeros_like(dq_des_12)
        tau_12 = np.asarray(tau_12, dtype=np.float64).reshape(12)
        kp_12 = np.asarray(kp_12, dtype=np.float64).reshape(12)
        kd_12 = np.asarray(kd_12, dtype=np.float64).reshape(12)

        msg = JointCommandArray()
        msg.commands = []

        for i in range(12):
            lim = self._limits_for_motor(self.MJ_TO_UNITREE[i])

            q_des = clamp(float(q_des_12[self.MJ_TO_UNITREE[i]]), lim.q_min, lim.q_max)

            dq_cap = lim.dq_max
            tau_cap = lim.tau_max
            if use_stand_limits:
                dq_cap = min(dq_cap, self.stand_dq_max)
                tau_cap = min(tau_cap, self.stand_tau_max)

            dq_des = clamp_abs(float(dq_des_12[self.MJ_TO_UNITREE[i]]), dq_cap)
            tau = clamp_abs(float(tau_12[self.MJ_TO_UNITREE[i]]), tau_cap)

            cmd = JointCommand()
            cmd.position = q_des
            cmd.velocity = dq_des
            cmd.torque = tau
            cmd.kp = float(kp_12[self.MJ_TO_UNITREE[i]])
            cmd.kd = float(kd_12[self.MJ_TO_UNITREE[i]])

            msg.commands.append(cmd)

        self.joint_cmd_pub.publish(msg)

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

        # Contact from foot force (MINIMAL CHANGE: use hysteresis + debounce + bias adaptation)
        contact_forces = self.current_foot_force.data
        if len(contact_forces) < 4:
            return None, None, None
        contact = self.update_contact_state(contact_forces)

        return qpos, qvel, contact

    # -----------------------------
    # Standup routine
    # -----------------------------
    def standup_step(self) -> bool:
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
        alpha = float(np.clip(t / max(self.standup_duration, 1e-6), 0.0, 1.0))
        alpha_s = alpha * alpha * (3.0 - 2.0 * alpha)
        q_des = (1.0 - alpha_s) * self.q_stand_start + alpha_s * self.q_stand

        dt = float(config.dt)
        q_cmd = np.zeros(12, dtype=np.float64)
        for i in range(12):
            q_cmd[i] = rate_limit(float(q_des[i]), float(self.q_prev_cmd[i]), self.stand_rate_q, dt)
        self.q_prev_cmd = q_cmd.copy()

        dq_cmd = np.zeros(12, dtype=np.float64)
        tau = np.zeros(12, dtype=np.float64)

        kp = np.full(12, self.stand_kp, dtype=np.float64)
        kd = np.full(12, self.stand_kd, dtype=np.float64)

        self.publish_joint_command_array(q_cmd, dq_cmd, tau, kp, kd, use_stand_limits=False)

        if t >= (self.standup_duration + self.standup_hold):
            return True
        return False

    # -----------------------------
    # Main loop
    # -----------------------------
    def run(self):
        qpos, qvel, contact = self.get_state()
        if qpos is None or qvel is None or contact is None:
            self.get_logger().info("None values, skipping")
            return

        # MPC input
        ref_base_lin_vel = np.array([0.1, 0., 0.0], dtype=np.float64)
        ref_base_ang_vel = np.array([0., 0.0, 0.], dtype=np.float64)
        input = np.array([
            ref_base_lin_vel[0], ref_base_lin_vel[1], ref_base_lin_vel[2],
            ref_base_ang_vel[0], ref_base_ang_vel[1], ref_base_ang_vel[2],
            config.robot_height
        ], dtype=np.float64)

        if self.counter >= self.max_mpc_iterations:
            return

        # WARMUP
        if self.mode == Mode.WARMUP:
            tau, q, dq, X, U, V, backoffs, Phi_x, Phi_u, parameter, K = self.mpc.run(qpos, qvel, input, contact)

            if self.first:
                self.first = False
                self.mode = Mode.STANDUP
                self.standup_start_time = None
                self.hold_start_time = None
                self.get_logger().info("Warmup done. Entering STANDUP routine.")
                return

            self.mode = Mode.STANDUP
            self.standup_start_time = None
            self.hold_start_time = None
            return

        # STANDUP
        if self.mode == Mode.STANDUP:
            done = self.standup_step()
            if done:
                self.mode = Mode.HOLD
                self.hold_start_time = None
                self.get_logger().info("Standup complete. Holding stand pose for 5 seconds.")
            return

        # HOLD
        if self.mode == Mode.HOLD:
            if self.hold_start_time is None:
                self.hold_start_time = self.now_s()

            q_cmd = self.q_prev_cmd if self.q_prev_cmd is not None else self.q_stand
            dq_cmd = np.zeros(12, dtype=np.float64)
            tau = np.zeros(12, dtype=np.float64)

            kp = np.full(12, self.stand_kp, dtype=np.float64)
            kd = np.full(12, self.stand_kd, dtype=np.float64)

            self.publish_joint_command_array(q_cmd, dq_cmd, tau, kp, kd, use_stand_limits=True)

            if (self.now_s() - self.hold_start_time) >= self.hold_duration:
                self.mode = Mode.MPC
                self.get_logger().info("Hold complete. Starting MPC.")
            return

        # MPC
        if self.mode == Mode.MPC:
            now = self.now_s()
            # self.get_logger().info(f"{qpos[:3]}")
            start = time.perf_counter()
            taus, qs, dqs, X, U, V, backoffs, Phi_x, Phi_u, parameter, K = self.mpc.run(qpos, qvel, input, contact)
            self.publish_plan(X, U, K)
            end = time.perf_counter()
            # self.get_logger().info(f"dt: {end - start}")

            # Save X
            X_path = os.path.join(self.X_dir, f"X_{self.X_iter:05d}.npy")
            np.save(X_path, np.asarray(X))
            self.X_iter += 1
            U_path = os.path.join(self.U_dir, f"U_{self.U_iter:05d}.npy")
            np.save(U_path, np.asarray(U))
            self.U_iter += 1

            self._last_mpc_tau = np.asarray(taus, dtype=np.float64).reshape(12)
            self._last_mpc_q = np.asarray(qs, dtype=np.float64).reshape(12)
            self._last_mpc_dq = np.asarray(dqs, dtype=np.float64).reshape(12)

            q_cmd = self._last_mpc_q
            dq_cmd = self._last_mpc_dq
            tau = self._last_mpc_tau
            # self.get_logger().info(f"{tau}")
            # self.get_logger().info(f"{self.counter}")
            kp = np.full(12, self.mpc_kp, dtype=np.float64)  # or separate MPC tracking gains
            kd = np.full(12, self.mpc_kd, dtype=np.float64)
            # self.publish_joint_command_array(q_cmd, dq_cmd, tau, kp, kd, use_stand_limits=False)

            self._mpc_hold_start_time = now
            self.counter += 1
            return


def main(args=None):
    rclpy.init(args=args)
    node = RunQuadConstrained()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
