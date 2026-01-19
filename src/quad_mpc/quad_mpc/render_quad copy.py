import threading
import time
from typing import Dict, Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor

from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState

import quad_mpc.mpx.mpx.config.config_go2 as config
import mujoco
import mujoco.viewer
import os
import tempfile

def normalize_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return q
    return q / n


def inject_ground_plane(xml: str, *, ground_z: float = 0.0, half_size_xy: float = 50.0) -> str:
    # Insert a plane geom into the first <worldbody> block
    ground_geom = f"""
    <geom name="ground" type="plane"
          pos="0 0 {ground_z}"
          size="{half_size_xy} {half_size_xy} 0.1"
          rgba="0.8 0.8 0.8 1"
          contype="1" conaffinity="1"
          friction="1 0.005 0.0001"/>
    """
    if "<worldbody>" not in xml:
        raise RuntimeError("MJCF has no <worldbody> tag; cannot inject ground plane safely.")
    return xml.replace("<worldbody>", "<worldbody>\n" + ground_geom, 1)


class RenderQuad(Node):
    """
    Minimal: render MuJoCo model + injected ground plane, and (optionally) teleport from ROS.
    If you just want the surface, you can run it without publishing ROS topics; it will show
    the ground plane and whatever default pose your MJCF initializes.
    """

    def __init__(
        self,
        model_path: str,
        rate_hz: float = 60.0,
        odom_topic: str = "/vicon/odom",
        joint_state_topic: str = "/go2/lowstate/joint_states",
        enable_ros_teleport: bool = True,
    ):
        super().__init__("render_quad")

        self.enable_ros_teleport = enable_ros_teleport

        # --- ROS subscriptions (optional) ---
        self.current_odom: Optional[Odometry] = None
        self.current_joint_state: Optional[JointState] = None

        if self.enable_ros_teleport:
            self.create_subscription(Odometry, odom_topic, self.odom_callback, 1)
            self.create_subscription(JointState, joint_state_topic, self.joint_state_callback, 10)

        # --- Load MJCF and inject ground ---
        # --- Load MJCF text ---
        with open(model_path, "r") as f:
            xml = f.read()

        # --- Inject ground ---
        xml = inject_ground_plane(xml, ground_z=0.0, half_size_xy=50.0)

        # --- Write temp XML in the SAME directory as the original model ---
        model_dir = os.path.dirname(os.path.abspath(model_path))
        fd, tmp_xml_path = tempfile.mkstemp(prefix="go2_with_ground_", suffix=".xml", dir=model_dir)
        os.close(fd)

        with open(tmp_xml_path, "w") as f:
            f.write(xml)

        # --- Load by PATH so MuJoCo can resolve assets/base_0.obj correctly ---
        self.model = mujoco.MjModel.from_xml_path(tmp_xml_path)
        self.data = mujoco.MjData(self.model)

        self._tmp_xml_path = tmp_xml_path  # optional, for debugging

        self.dt = 1.0 / float(rate_hz)

        # Optional motor mapping (only used if enable_ros_teleport=True)
        self.MOTOR_TO_MJ = {
            0: "FR_hip_joint",   1: "FR_thigh_joint",  2: "FR_calf_joint",
            3: "FL_hip_joint",   4: "FL_thigh_joint",  5: "FL_calf_joint",
            6: "RR_hip_joint",   7: "RR_thigh_joint",  8: "RR_calf_joint",
            9: "RL_hip_joint",  10: "RL_thigh_joint", 11: "RL_calf_joint",
        }

        self._mj_qpos_adr: Dict[str, int] = {}
        self._mj_dof_adr: Dict[str, int] = {}
        if self.enable_ros_teleport:
            self._build_mujoco_joint_address_maps()

    # ---------------- ROS callbacks ----------------
    def odom_callback(self, msg: Odometry):
        self.current_odom = msg

    def joint_state_callback(self, msg: JointState):
        self.current_joint_state = msg

    # ---------------- MuJoCo mapping helpers ----------------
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
                    f"MuJoCo joint '{mj_joint_name}' not found. Update MOTOR_TO_MJ. "
                    f"Sample MJCF joints: {sample}"
                )
            self._mj_qpos_adr[mj_joint_name] = int(self.model.jnt_qposadr[jid])
            self._mj_dof_adr[mj_joint_name] = int(self.model.jnt_dofadr[jid])

    # ---------------- State conversion (optional) ----------------
    def build_qpos_qvel(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.current_odom is None or self.current_joint_state is None:
            return None, None

        odom = self.current_odom
        js = self.current_joint_state

        qpos = np.array(self.data.qpos, dtype=np.float64, copy=True)
        qvel = np.array(self.data.qvel, dtype=np.float64, copy=True)

        # --- Base pose ---
        p = odom.pose.pose.position
        q = odom.pose.pose.orientation  # ROS: (x,y,z,w)

        if self.model.nq >= 7:
            qpos[0] = p.x
            qpos[1] = p.y
            qpos[2] = p.z
            q_wxyz = normalize_quat_wxyz(np.array([q.w, q.x, q.y, q.z], dtype=np.float64))
            qpos[3:7] = q_wxyz

        # --- Base twist ---
        tw = odom.twist.twist
        if self.model.nv >= 6:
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

        # --- Apply motor -> MJCF mapping via MuJoCo addresses ---
        for midx, mj_joint_name in self.MOTOR_TO_MJ.items():
            mname = f"motor_{midx}"
            qj = float(name_to_pos.get(mname, 0.0))
            dqj = float(name_to_vel.get(mname, 0.0))
            qpos[self._mj_qpos_adr[mj_joint_name]] = qj
            qvel[self._mj_dof_adr[mj_joint_name]] = dqj

        return qpos, qvel

    def teleport_and_forward(self, qpos: np.ndarray, qvel: np.ndarray):
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

    # ---------------- Viewer loop (main thread) ----------------
    def run_viewer_loop(self):
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while viewer.is_running():
                if self.enable_ros_teleport:
                    qpos, qvel = self.build_qpos_qvel()
                    if qpos is not None:
                        self.teleport_and_forward(qpos, qvel)
                else:
                    # Just keep the viewer alive and render the model + ground
                    mujoco.mj_forward(self.model, self.data)

                viewer.sync()
                time.sleep(self.dt)


def spin_ros_in_background(node: Node):
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()


def main():
    rclpy.init()

    model_path = config.model_path

    # If you truly want ONLY the surface, set enable_ros_teleport=False
    node = RenderQuad(
        model_path=model_path,
        rate_hz=60.0,
        odom_topic="/vicon/odom",
        joint_state_topic="/go2/lowstate/joint_states",
        enable_ros_teleport=False,  # <-- ground plane + default pose only
    )

    # Only spin ROS if we're consuming topics
    if node.enable_ros_teleport:
        t = threading.Thread(target=spin_ros_in_background, args=(node,), daemon=True)
        t.start()

    try:
        node.run_viewer_loop()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
