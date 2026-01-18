import rclpy

import jax.numpy as jnp
import jax
import mujoco
# Update JAX configuration
jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
 
import numpy as np
 
import mpx.utils.mpc_wrapper as mpc_wrapper
import mpx.config.config_aliengo as config

robot_name = "go2"
robot_feet_geom_names = dict(FR='FR',FL='FL', RR='RR' , RL='RL')
robot_leg_joints = dict(FR=['FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint', ],
                        FL=['FL_hip_joint', 'FL_thigh_joint', 'FL_calf_joint', ],
                        RR=['RR_hip_joint', 'RR_thigh_joint', 'RR_calf_joint', ],
                        RL=['RL_hip_joint', 'RL_thigh_joint', 'RL_calf_joint'])

mpc = mpc_wrapper.MPCControllerWrapper(config)
tau = jnp.zeros(config.n_joints)
q = config.q0.copy()
dq = jnp.zeros(config.n_joints)
mpc.robot_height = config.robot_height
qpos = None
qvel = None
mpc.reset(qpos, qvel)
# qpos = env.mjData.qpos.copy()
# qvel = env.mjData.qvel.copy()
qpos = None
qvel = None


ref_base_lin_vel =  np.array([0., 0., 0.3])
ref_base_ang_vel =  np.array([0., 0., 0.])

input = np.array([ref_base_lin_vel[0],ref_base_lin_vel[1],ref_base_lin_vel[2],
                    ref_base_ang_vel[0],ref_base_ang_vel[1],ref_base_ang_vel[2],
                    config.robot_height])

# contact_temp, _ = env.feet_contact_state()
contact_temp, _ = None

contact = np.array([contact_temp[robot_feet_geom_names[leg]] for leg in ['FL','FR','RL','RR']])
tau, q, dq = mpc.run(qpos, qvel, input, contact)