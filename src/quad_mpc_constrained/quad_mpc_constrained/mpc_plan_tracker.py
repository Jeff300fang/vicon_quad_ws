from __future__ import annotations

import numpy as np
import mujoco
import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32MultiArray

from quad_msgs.msg import JointCommand, JointCommandArray, MPCPlan
import quad_mpc_constrained.mpx.mpx.config.config_go2 as config

from dataclasses import dataclass
from typing import Dict, Optional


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


def normalize_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return q
    return q / n


class MPCPlanTracker(Node):
    def __init__(self):
        super().__init__("mpc_plan_tracker")

        self.create_subscription(Odometry, "/vicon/odom", self.odom_cb, 1)
        self.create_subscription(JointState, "/go2/lowstate/joint_states", self.js_cb, 10)
        self.create_subscription(Int32MultiArray, "/go2/lowstate/foot_force", self.ff_cb, 10)
        self.create_subscription(MPCPlan, "/mpc_plan", self.plan_cb, 1)

        self.joint_cmd_pub = self.create_publisher(JointCommandArray, "/cmd_joints", 10)

        self.model = mujoco.MjModel.from_xml_path(config.model_path)

        self.MOTOR_TO_MJ = {
            0: "FR_hip_joint",   1: "FR_thigh_joint",  2: "FR_calf_joint",
            3: "FL_hip_joint",   4: "FL_thigh_joint",  5: "FL_calf_joint",
            6: "RR_hip_joint",   7: "RR_thigh_joint",  8: "RR_calf_joint",
            9: "RL_hip_joint",  10: "RL_thigh_joint", 11: "RL_calf_joint",
        }

        self.MJ_TO_UNITREE = {
            0: 3, 1: 4, 2: 5,
            3: 0, 4: 1, 5: 2,
            6: 9, 7: 10, 8: 11,
            9: 6, 10: 7, 11: 8,
        }

        tau_max = 15.0
        self.LIM_HIP   = JointLimits(q_min=-0.75, q_max=+0.75, dq_max=12.0, tau_max=tau_max)
        self.LIM_THIGH = JointLimits(q_min=-3.35, q_max=+1.45, dq_max=15.0, tau_max=tau_max)
        self.LIM_CALF  = JointLimits(q_min=-2.60, q_max=-0.95, dq_max=15.0, tau_max=tau_max)

        self._mj_qpos_adr: Dict[str, int] = {}
        self._mj_dof_adr: Dict[str, int] = {}
        self._build_mujoco_joint_address_maps()

        self.current_odom = None
        self.current_joint_state = None
        self.current_foot_force = None

        self.plan = None
        self._last_k = 0

        self.mpc_kp = 35.0
        self.mpc_kd = 4.0

        self.create_timer(config.dt, self.tick)
        self.get_logger().info("MPCPlanTracker started.")

    def _build_mujoco_joint_address_maps(self):
        for mj_joint_name in self.MOTOR_TO_MJ.values():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, mj_joint_name)
            if jid < 0:
                raise RuntimeError(f"MuJoCo joint '{mj_joint_name}' not found in model.")
            self._mj_qpos_adr[mj_joint_name] = int(self.model.jnt_qposadr[jid])
            self._mj_dof_adr[mj_joint_name] = int(self.model.jnt_dofadr[jid])

    def _limits_for_motor(self, motor_idx: int) -> JointLimits:
        j = motor_idx % 3
        if j == 0: return self.LIM_HIP
        if j == 1: return self.LIM_THIGH
        return self.LIM_CALF

    # ---------- callbacks ----------
    def odom_cb(self, msg: Odometry): self.current_odom = msg
    def js_cb(self, msg: JointState): self.current_joint_state = msg
    def ff_cb(self, msg: Int32MultiArray): self.current_foot_force = msg

    def plan_cb(self, msg: MPCPlan):
        N, nx, nu = msg.n, msg.nx, msg.nu
        X = np.asarray(msg.x, dtype=np.float64).reshape((N + 1, nx))
        U = np.asarray(msg.u, dtype=np.float64).reshape((N, nu))
        K = np.asarray(msg.k, dtype=np.float64).reshape((N, nu, nx))

        t0 = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec

        self.plan = {"X": X, "U": U, "K": K, "dt": float(msg.dt), "t0": float(t0),
                     "N": int(N), "nx": int(nx), "nu": int(nu)}
        self._last_k = 0

    # ---------- state ----------
    def get_qpos_qvel(self):
        if self.current_odom is None or self.current_joint_state is None:
            return None, None

        odom = self.current_odom
        js = self.current_joint_state

        qpos = np.zeros(self.model.nq, dtype=np.float64)
        qvel = np.zeros(self.model.nv, dtype=np.float64)

        p = odom.pose.pose.position
        q = odom.pose.pose.orientation
        qpos[0:3] = [p.x, p.y, p.z]
        qpos[3:7] = normalize_quat_wxyz(np.array([q.w, q.x, q.y, q.z], dtype=np.float64))

        tw = odom.twist.twist
        qvel[0:6] = [tw.linear.x, tw.linear.y, tw.linear.z, tw.angular.x, tw.angular.y, tw.angular.z]

        name_to_pos = {n: float(js.position[i]) for i, n in enumerate(js.name) if i < len(js.position)}
        name_to_vel = {n: float(js.velocity[i]) for i, n in enumerate(js.name) if i < len(js.velocity)}

        for midx, mj_joint_name in self.MOTOR_TO_MJ.items():
            mname = f"motor_{midx}"
            qj = float(name_to_pos.get(mname, 0.0))
            dqj = float(name_to_vel.get(mname, 0.0))
            qpos[self._mj_qpos_adr[mj_joint_name]] = qj
            qvel[self._mj_dof_adr[mj_joint_name]] = dqj

        return qpos, qvel

    def pack_x_61(self, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        """
        MUST match the 61-state definition used by the MPC solver.
        This is a reasonable default for many Go2 MPC stacks:
          x = [p(3), quat(4), q(12), v_base(6), dq(12), extras(61-37)]
        extras are set to nominal zeros (or config values) unless you define them.
        """
        p = qpos[0:3]
        quat = qpos[3:7]

        qj = np.zeros(12, dtype=np.float64)
        dqj = np.zeros(12, dtype=np.float64)
        for midx, mj_name in self.MOTOR_TO_MJ.items():
            qj[midx] = qpos[self._mj_qpos_adr[mj_name]]
            dqj[midx] = qvel[self._mj_dof_adr[mj_name]]

        v_base = qvel[0:6]

        core = np.concatenate([p, quat, qj, v_base, dqj], axis=0)  # 3+4+12+6+12 = 37
        x = np.zeros(61, dtype=np.float64)
        x[:37] = core
        # x[37:] = 0 by default; replace with your true extras if needed
        return x

    def publish_joint_command_array(self, q_des_12, dq_des_12, tau_12):
        msg = JointCommandArray()
        msg.commands = []

        q_des_12 = np.asarray(q_des_12, dtype=np.float64).reshape(12)
        dq_des_12 = np.asarray(dq_des_12, dtype=np.float64).reshape(12)
        tau_12 = np.asarray(tau_12, dtype=np.float64).reshape(12)
        dq_des_12 = np.zeros_like(dq_des_12)

        kp_12 = np.full(12, self.mpc_kp, dtype=np.float64)
        kd_12 = np.full(12, self.mpc_kd, dtype=np.float64)

        for i in range(12):
            lim = self._limits_for_motor(self.MJ_TO_UNITREE[i])

            q_des = clamp(float(q_des_12[self.MJ_TO_UNITREE[i]]), lim.q_min, lim.q_max)
            dq_des = clamp_abs(float(dq_des_12[self.MJ_TO_UNITREE[i]]), lim.dq_max)
            tau = clamp_abs(float(tau_12[self.MJ_TO_UNITREE[i]]), lim.tau_max)

            cmd = JointCommand()
            cmd.position = q_des
            cmd.velocity = dq_des
            cmd.torque = tau
            cmd.kp = float(kp_12[self.MJ_TO_UNITREE[i]])
            cmd.kd = float(kd_12[self.MJ_TO_UNITREE[i]])
            msg.commands.append(cmd)

        self.joint_cmd_pub.publish(msg)

    def tick(self):
        if self.plan is None:
            return

        qpos, qvel = self.get_qpos_qvel()
        if qpos is None:
            return

        x = self.pack_x_61(qpos, qvel)

        X = self.plan["X"]
        U = self.plan["U"]
        K = self.plan["K"]
        N = self.plan["N"]
        dt = self.plan["dt"]
        t0 = self.plan["t0"]

        # current time (ROS) for consistent phase tracking
        now = self.get_clock().now().to_msg()
        t_now = now.sec + 1e-9 * now.nanosec

        k_time = int(np.floor(max(0.0, t_now - t0) / max(1e-6, dt)))
        k_time = int(np.clip(k_time, 0, N - 1))

        # local window + monotone
        k_min = max(self._last_k, k_time - 4)
        k_max = min(N - 1, k_time + 4)

        diffs = X[k_min:k_max + 1] - x[None, :]
        d2 = np.sum(diffs * diffs, axis=1)
        k = k_min + int(np.argmin(d2))
        k = max(k, self._last_k)
        self._last_k = k

        dx = x - X[k]
        tau_cmd = U[k] + K[k] @ dx          # (12,)
        tau_cmd = np.asarray(tau_cmd, dtype=np.float64).reshape(12)

        # Optional: track joint positions from plan (assumes q slice starts at 7)
        q_cmd = X[k + 1][7:7+12]
        dq_cmd = np.zeros(12, dtype=np.float64)

        self.publish_joint_command_array(q_cmd, dq_cmd, tau_cmd)


def main():
    rclpy.init()
    node = MPCPlanTracker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
