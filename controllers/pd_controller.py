import numpy as np
import pybullet as p

def pd_position_control(
    body_id: int,
    joint_ids,
    target_positions,
    kp: float = 70.0,
    kd: float = 4.0,
    max_force: float = 120.0,
):
    """
    Torque-based PD controller (stable, RL-friendly).
    - Adds velocity clipping to reduce high-frequency oscillation
    - Supports scalar or per-joint max_force
    """
    joint_ids = list(joint_ids)
    q_des = np.asarray(target_positions, dtype=np.float32)

    js = p.getJointStates(body_id, joint_ids)
    q = np.asarray([s[0] for s in js], dtype=np.float32)
    qd = np.asarray([s[1] for s in js], dtype=np.float32)

    # ✅ 1) 速度限幅（非常有效，防抖）
    qd = np.clip(qd, -25.0, 25.0)

    # PD
    tau = kp * (q_des - q) - kd * qd

    # ✅ 2) 扭矩限幅：支持标量或逐关节数组
    if np.isscalar(max_force):
        tau = np.clip(tau, -float(max_force), +float(max_force))
    else:
        mf = np.asarray(max_force, dtype=np.float32)
        tau = np.clip(tau, -mf, +mf)

    p.setJointMotorControlArray(
        bodyUniqueId=body_id,
        jointIndices=joint_ids,
        controlMode=p.TORQUE_CONTROL,
        forces=tau.tolist(),
    )