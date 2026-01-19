import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
import numpy as np
import mujoco
from typing import Dict
from std_msgs.msg import Int32MultiArray
import os

import jax
import quad_mpc.mpx.mpx.utils.mpc_wrapper as mpc_wrapper
import quad_mpc.mpx.mpx.config.config_go2 as config

# Update JAX configuration
jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

from dataclasses import dataclass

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

class RunQuad(Node):
    def __init__(self):
        super().__init__('quad_mpc')
        self.create_subscription(Odometry, '/vicon/odom', self.odom_callback, 1)
        self.create_subscription(JointState, '/go2/lowstate/joint_states', self.joint_state_callback, 10)
        self.create_subscription(Int32MultiArray, '/go2/lowstate/foot_force', self.foot_force_callback, 10)
        self.joint_cmd_pub = self.create_publisher(JointState, '/cmd_joints', 10)

        self.current_odom = None
        self.current_joint_state = None
        self.current_foot_force = None
        self.create_timer(
            config.dt,
            self.run
        )
        self.model = mujoco.MjModel.from_xml_path(config.model_path)

        self.MOTOR_TO_MJ = {
            # Swap front legs: motors 0..2 -> FR, motors 3..5 -> FL
            0: "FR_hip_joint",   1: "FR_thigh_joint",  2: "FR_calf_joint",
            3: "FL_hip_joint",   4: "FL_thigh_joint",  5: "FL_calf_joint",

            # Swap rear legs: motors 6..8 -> RR, motors 9..11 -> RL
            6: "RR_hip_joint",   7: "RR_thigh_joint",  8: "RR_calf_joint",
            9: "RL_hip_joint",  10: "RL_thigh_joint", 11: "RL_calf_joint",
        }
        self.FOOT_TO_MJ = {
            "FL": 0, "FR": 1,
            "RL": 2, "RR": 3,
        }

        self.LIM_HIP   = JointLimits(q_min=-0.75, q_max=+0.75, dq_max=12.0, tau_max=25.0)
        self.LIM_THIGH = JointLimits(q_min=-3.35, q_max=+1.45, dq_max=15.0, tau_max=25.0)
        self.LIM_CALF  = JointLimits(q_min=-2.60, q_max=-0.95, dq_max=15.0, tau_max=25.0)

        self.contact_joint_order = ['FL','FR','RL','RR']
        self._mj_qpos_adr: Dict[str, int] = {}
        self._mj_dof_adr: Dict[str, int] = {}
        self._build_mujoco_joint_address_maps()

        self.mpc = mpc_wrapper.MPCControllerWrapper(config)
        self.first = True
        self.log_dir = "/home/jeff/logs"
        os.makedirs(self.log_dir, exist_ok=True)
        self.counter = 0

    def _limits_for_motor(self, motor_idx: int) -> JointLimits:
        # motors are grouped per leg as [hip, thigh, calf]
        j = motor_idx % 3
        if j == 0:
            return self.LIM_HIP
        elif j == 1:
            return self.LIM_THIGH
        else:
            return self.LIM_CALF

    def _build_mujoco_joint_address_maps(self):
        # Verify that all target joints exist in the MJCF and compute qpos/dof addresses
        for mj_joint_name in self.MOTOR_TO_MJ.values():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, mj_joint_name)
            if jid < 0:
                # Provide helpful diagnostics: show a few joint names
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

    def odom_callback(self, odom_msg: Odometry):
        self.current_odom = odom_msg
    
    def joint_state_callback(self, msg: JointState):
        self.current_joint_state = msg
    
    def foot_force_callback(self, msg: Int32MultiArray):
        self.current_foot_force = msg

    def get_state(self):
        if self.current_odom is None or self.current_joint_state is None or self.current_foot_force is None:
            return None, None, None
        odom = self.current_odom
        js = self.current_joint_state
        qpos = np.zeros(self.model.nq)
        qvel = np.zeros(self.model.nv)

        p = odom.pose.pose.position
        q = odom.pose.pose.orientation

        qpos[0] = p.x
        qpos[1] = p.y
        qpos[2] = p.z

        q_wxyz = normalize_quat_wxyz(np.array([q.w, q.x, q.y, q.z]))
        qpos[3:7] = q_wxyz

        tw = odom.twist.twist
        qvel[0] = tw.linear.x
        qvel[1] = tw.linear.y
        qvel[2] = tw.linear.z

        qvel[3] = tw.angular.x
        qvel[4] = tw.angular.y
        qvel[5] = tw.angular.z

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
        contact = np.zeros(4)
        contact_forces = self.current_foot_force.data
        for i in range(4):
            contact[i] = contact_forces[self.FOOT_TO_MJ[self.contact_joint_order[i]]] > 14

        return qpos, qvel, contact

    def run(self):
        qpos, qvel, contact = self.get_state()
        if qpos is None or qvel is None or contact is None:
            self.get_logger().info("None values, skipping")
            return
        # self.get_logger().info(f"Qpos: {qpos} Qvel: {qvel} Contact: {contact}")
        ref_base_lin_vel =  np.array([0., 0., 0.])
        ref_base_ang_vel =  np.array([0., 0., 0.])
        input = np.array([ref_base_lin_vel[0],ref_base_lin_vel[1],ref_base_lin_vel[2],
                    ref_base_ang_vel[0],ref_base_ang_vel[1],ref_base_ang_vel[2],
                    config.robot_height])
        if self.counter >= 50:
            return
        taus, qs, dqs, X = self.mpc.run(qpos, qvel, input, contact)
        if self.first:
            np.save(f"{self.log_dir}/X_latest.npy", np.asarray(X))
            self.first = False
        self.get_logger().info(f"TAU: {taus}")
        self.get_logger().info(f"----------")
        self.get_logger().info(f"q: {qs}")
        self.get_logger().info(f"----------")
        self.get_logger().info(f"dq: {dqs}")
        self.get_logger().info(f"##########")
        joint_cmd = JointState()
        joint_cmd.name = [f"motor_{i}" for i in range(12)]

        # Ensure numpy arrays for indexing
        taus = np.asarray(taus, dtype=np.float64)
        qs   = np.asarray(qs,   dtype=np.float64)
        dqs  = np.asarray(dqs,  dtype=np.float64)

        for i in range(12):
            lim = self._limits_for_motor(i)

            # Clamp torque and velocity directly
            tau_i = clamp_abs(float(taus[i]), lim.tau_max)
            dq_i  = clamp_abs(float(dqs[i]),  lim.dq_max)

            # Clamp desired position to soft joint limits
            q_des = clamp(float(qs[i]), lim.q_min, lim.q_max)

            joint_cmd.position.append(q_des)
            joint_cmd.velocity.append(dq_i)
            joint_cmd.effort.append(tau_i)
        self.joint_cmd_pub.publish(joint_cmd)
        self.counter += 1


def main(args=None):
    rclpy.init(args=args)
    node = RunQuad()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()