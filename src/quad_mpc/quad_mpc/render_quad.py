import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor

from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32MultiArray

import quad_mpc.mpx.mpx.config.config_go2 as config
import mujoco
import mujoco.viewer

def normalize_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return q
    return q / n


class RenderQuad(Node):
    """
    ROS node that buffers the latest Odometry + JointState, and renders a MuJoCo Go2 model
    by teleporting qpos/qvel each tick.

    Key properties:
      - Uses a robust mapping: ROS "motor_i" -> semantic MJCF joint name -> MuJoCo qpos/qvel address
      - Does NOT assume MuJoCo joint ordering in qpos[7:]
      - Works even if MJCF joint layout is not contiguous or not in a simple FL/FR/RL/RR order
    """

    def __init__(
        self,
        model_path: str,
        rate_hz: float = 100.0,
        odom_topic: str = "/vicon/odom",
        joint_state_topic: str = "/go2/lowstate/joint_states",
        world_frame: str = "map",
    ):
        super().__init__("render_quad")

        # --- ROS subscriptions ---
        self.create_subscription(Odometry, odom_topic, self.odom_callback, 1)
        self.create_subscription(JointState, joint_state_topic, self.joint_state_callback, 10)
        self.create_subscription(Int32MultiArray, '/go2/lowstate/foot_force', self.foot_force_callback, 10)


        self.current_odom: Optional[Odometry] = None
        self.current_joint_state: Optional[JointState] = None

        # --- MuJoCo model/data ---
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)

        self.world_frame = world_frame
        self.dt = 1.0 / float(rate_hz)

        # -----------------------
        # Mapping: Unitree motor indices -> MJCF joint names
        #
        # Canonical Go2 leg motor ordering (commonly used by Unitree examples):
        #   0  FL_hip     1  FL_thigh     2  FL_calf
        #   3  FR_hip     4  FR_thigh     5  FR_calf
        #   6  RL_hip     7  RL_thigh     8  RL_calf
        #   9  RR_hip    10  RR_thigh    11  RR_calf
        #
        # IMPORTANT:
        #   The MJCF joint names must match your model's actual joint 'name=' strings.
        #   If your model uses suffixes like "_joint", update the strings below accordingly.
        # -----------------------
        # self.MOTOR_TO_MJ: Dict[int, str] = {
        #     0: "FL_hip_joint",
        #     1: "FL_thigh_joint",
        #     2: "FL_calf_joint",
        #     3: "FR_hip_joint",
        #     4: "FR_thigh_joint",
        #     5: "FR_calf_joint",
        #     6: "RL_hip_joint",
        #     7: "RL_thigh_joint",
        #     8: "RL_calf_joint",
        #     9: "RR_hip_joint",
        #     10: "RR_thigh_joint",
        #     11: "RR_calf_joint",
        # }
        self.MOTOR_TO_MJ = {
            # Swap front legs: motors 0..2 -> FR, motors 3..5 -> FL
            0: "FR_hip_joint",   1: "FR_thigh_joint",  2: "FR_calf_joint",
            3: "FL_hip_joint",   4: "FL_thigh_joint",  5: "FL_calf_joint",

            # Swap rear legs: motors 6..8 -> RR, motors 9..11 -> RL
            6: "RR_hip_joint",   7: "RR_thigh_joint",  8: "RR_calf_joint",
            9: "RL_hip_joint",  10: "RL_thigh_joint", 11: "RL_calf_joint",
        }

        self.FOOT_TO_MJ = {
            0: "FR", 1: "FL",
            2: "RR", 3: "RL",
        }

        # Build MuJoCo address maps for qpos/qvel for each MJCF joint name
        self._mj_qpos_adr: Dict[str, int] = {}
        self._mj_dof_adr: Dict[str, int] = {}
        self._build_mujoco_joint_address_maps()

        # Viewer (created in main thread)
        self.viewer = None

        # Debug throttles
        self._last_js_log_sec = -1
        self._last_missing_log_sec = -1

    # ---------------- ROS callbacks ----------------
    def odom_callback(self, msg: Odometry):
        self.current_odom = msg

    def joint_state_callback(self, msg: JointState):
        self.current_joint_state = msg

        # Light logging ~1 Hz
        now_sec = int(self.get_clock().now().nanoseconds // 1_000_000_000)
        if now_sec != self._last_js_log_sec and now_sec % 2 == 0:
            self._last_js_log_sec = now_sec

    def foot_force_callback(self, msg):
        forces = msg.data
        for i in range(4):
            self.get_logger().info(f"{self.FOOT_TO_MJ[i]}: {forces[i]}")

    # ---------------- MuJoCo mapping helpers ----------------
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

        # Optional: print addresses once
        self.get_logger().info("MuJoCo joint address map (qposadr/dofadr):")
        for midx in sorted(self.MOTOR_TO_MJ.keys()):
            mj = self.MOTOR_TO_MJ[midx]
            self.get_logger().info(
                f"  motor_{midx:02d} -> {mj}: qposadr={self._mj_qpos_adr[mj]} dofadr={self._mj_dof_adr[mj]}"
            )

    # ---------------- State conversion ----------------
    def build_qpos_qvel(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Convert latest ROS messages into MuJoCo qpos/qvel.

        Base:
          - qpos[0:3] = position
          - qpos[3:7] = quaternion wxyz
          - qvel[0:3] = linear velocity
          - qvel[3:6] = angular velocity

        Joints:
          - Use MuJoCo joint addresses; do not assume ordering in qpos[7:].
          - Read ROS JointState with names like "motor_i".
        """
        if self.current_odom is None or self.current_joint_state is None:
            return None, None

        odom = self.current_odom
        js = self.current_joint_state

        qpos = np.zeros(self.model.nq, dtype=np.float64)
        qvel = np.zeros(self.model.nv, dtype=np.float64)

        # --- Base pose ---
        p = odom.pose.pose.position
        q = odom.pose.pose.orientation  # ROS: (x,y,z,w)

        qpos[0] = p.x
        qpos[1] = p.y
        qpos[2] = p.z

        q_wxyz = normalize_quat_wxyz(np.array([q.w, q.x, q.y, q.z], dtype=np.float64))
        qpos[3:7] = q_wxyz

        # --- Base twist ---
        tw = odom.twist.twist
        qvel[0] = tw.linear.x
        qvel[1] = tw.linear.y
        qvel[2] = tw.linear.z
        qvel[3] = tw.angular.x
        qvel[4] = tw.angular.y
        qvel[5] = tw.angular.z

        # --- JointState dictionaries ---
        name_to_pos: Dict[str, float] = {}
        for i, name in enumerate(js.name):
            if i < len(js.position):
                name_to_pos[name] = float(js.position[i])

        name_to_vel: Dict[str, float] = {}
        for i, name in enumerate(js.name):
            if i < len(js.velocity):
                name_to_vel[name] = float(js.velocity[i])

        # Warn if we are missing expected motor keys (throttle ~1 Hz)
        now_sec = int(self.get_clock().now().nanoseconds // 1_000_000_000)
        if now_sec != self._last_missing_log_sec:
            self._last_missing_log_sec = now_sec
            missing = []
            for midx in sorted(self.MOTOR_TO_MJ.keys()):
                mname = f"motor_{midx}"
                if mname not in name_to_pos:
                    missing.append(mname)
            if missing:
                self.get_logger().warn(
                    f"JointState missing motor positions for {missing[:6]}{'...' if len(missing) > 6 else ''}. "
                    f"Check your publisher names."
                )

        # --- Apply motor -> MJCF mapping via MuJoCo addresses ---
        for midx, mj_joint_name in self.MOTOR_TO_MJ.items():
            mname = f"motor_{midx}"

            qj = float(name_to_pos.get(mname, 0.0))
            dqj = float(name_to_vel.get(mname, 0.0))

            qpos[self._mj_qpos_adr[mj_joint_name]] = qj
            qvel[self._mj_dof_adr[mj_joint_name]] = dqj

        return qpos, qvel

    def teleport_and_forward(self, qpos: np.ndarray, qvel: np.ndarray):
        """
        Teleport MuJoCo to qpos/qvel and run mj_forward so visuals are consistent.
        """
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

    # ---------------- Viewer loop (main thread) ----------------
    def run_viewer_loop(self):
        """
        Create a passive viewer and keep it alive. Each iteration:
          - read latest ROS state
          - teleport MuJoCo
          - viewer.sync()
        """
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            self.viewer = viewer
            while viewer.is_running():
                qpos, qvel = self.build_qpos_qvel()
                if qpos is not None:
                    self.teleport_and_forward(qpos, qvel)
                    viewer.sync()
                time.sleep(self.dt)


def spin_ros_in_background(node: Node):
    """
    Spin ROS callbacks in a background thread so the main thread can own the MuJoCo viewer.
    """
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()


def main():
    rclpy.init()

    model_path = config.model_path

    node = RenderQuad(
        model_path=model_path,
        rate_hz=100.0,
        odom_topic="/vicon/odom",
        joint_state_topic="/go2/lowstate/joint_states",
        world_frame="map",
    )

    t = threading.Thread(target=spin_ros_in_background, args=(node,), daemon=True)
    t.start()

    try:
        node.run_viewer_loop()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
