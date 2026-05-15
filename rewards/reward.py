# quad_r1/rewards/reward.py
import numpy as np


def wrap_to_pi(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def compute_reward(
    *,
    progress: float,
    dist: float,
    v_toward: float,
    base_z: float,
    roll: float,
    pitch: float,
    z_ref: float,
    action: np.ndarray,
    prev_action: np.ndarray,
    slip: float,
    air_legs: int,
    foot_contact: np.ndarray,
    prev_foot_contact: np.ndarray,
    toe_heights: np.ndarray,
    base_vz: float,
    base_y: float,
    base_x: float,
    yaw: float,
    goal_dx: float,
    goal_dy: float,
    success: bool,
    fallen: bool,
    step_count: int,

    # obstacle info
    obstacle_touch: bool = False,
    wall_touch: bool = False,
    block_touch: bool = False,
    min_ray: float = 1.0,

    # training stage
    training_stage: str = "obstacle_easy",
) -> float:

    # =========================================================
    # 1) Basic parameters
    # =========================================================
    SUCCESS_REWARD = 1000.0
    TERMINAL_FALL_PENALTY = 250.0

    V_WALK_TARGET = 0.30
    PHASE_LEN = 26

    # =========================================================
    # 2) Walking reward weights
    # =========================================================
    W_ALIVE = 0.10

    # gait phase
    W_PHASE_CONSISTENCY = 1.25
    W_PHASE_MATCH_BONUS = 0.55

    # support pattern
    W_ONE_SWING_BONUS = 0.36
    W_TWO_AIR_PENALTY = 1.30
    W_THREE_AIR_PENALTY = 1.90
    W_ALL_AIR_PENALTY = 30.0

    # stability
    W_RP = 2.8
    W_RP_EXTRA = 6.0
    RP_LIM = 0.50

    W_Z_HEIGHT = 12.0
    W_BOUNCE = 4.0
    W_SLIP = 0.18

    # action regularization
    W_ACT = 0.006
    W_SMOOTH = 0.045

    # forward movement
    W_PROGRESS = 22.0
    W_BACK = 22.0
    W_V_TRACKING = 2.2
    W_V_TOWARD = 1.2

    # direction / goal
    W_DIST_GOAL = 1.2
    W_LINE = 0.45
    W_HEADING = 0.45

    # contact switching
    W_SWITCH_GOOD = 0.05
    W_SWITCH_BAD = 0.08

    # early no-forward penalty
    W_EARLY_NO_FORWARD = 1.8
    EARLY_X_LIMIT = 1.50
    EARLY_MIN_V = 0.05

    # collision penalty
    OBSTACLE_TOUCH_PENALTY = 3.0
    WALL_TOUCH_PENALTY = 7.0
    BLOCK_TOUCH_PENALTY = 18.0

    # =========================================================
    # 3) Data preprocessing
    # =========================================================
    prog = float(np.clip(progress, -0.15, 0.15))
    vt = float(np.clip(v_toward, -1.5, 1.5))
    d = float(np.clip(dist, 0.0, 100.0))

    rr = float(np.clip(roll, -1.5, 1.5))
    pp = float(np.clip(pitch, -1.5, 1.5))
    bz = float(np.clip(base_z, 0.0, 2.0))
    dz = bz - float(z_ref)

    a = np.asarray(action, dtype=np.float32)
    pa = np.asarray(prev_action, dtype=np.float32)

    fc = np.asarray(foot_contact, dtype=np.int32)
    pfc = np.asarray(prev_foot_contact, dtype=np.int32)

    desired_yaw = np.arctan2(goal_dy, goal_dx)
    yaw_err = wrap_to_pi(desired_yaw - yaw)

    # =========================================================
    # 4) Gait phase
    # env toe order: [FR, FL, RR, RL]
    # walking sequence: FR -> RL -> FL -> RR
    # =========================================================
    phase_id = (step_count // PHASE_LEN) % 4

    target_patterns = [
        np.array([0, 1, 1, 1], dtype=np.int32),  # FR swing
        np.array([1, 1, 1, 0], dtype=np.int32),  # RL swing
        np.array([1, 0, 1, 1], dtype=np.int32),  # FL swing
        np.array([1, 1, 0, 1], dtype=np.int32),  # RR swing
    ]

    target_fc = target_patterns[phase_id]
    phase_diff = int(np.sum(np.abs(fc - target_fc)))

    # =========================================================
    # 5) Reward accumulation
    # =========================================================
    r = 0.0

    # A. alive
    r += W_ALIVE

    # B. walking phase consistency
    r -= W_PHASE_CONSISTENCY * float(phase_diff)

    if phase_diff == 0:
        r += W_PHASE_MATCH_BONUS

    # C. support pattern
    if air_legs == 0:
        r += 0.02
    elif air_legs == 1:
        r += W_ONE_SWING_BONUS
    elif air_legs == 2:
        r -= W_TWO_AIR_PENALTY
    elif air_legs == 3:
        r -= W_THREE_AIR_PENALTY
    elif air_legs >= 4:
        r -= W_ALL_AIR_PENALTY

    if air_legs >= 2:
        r -= 0.80 * float(air_legs - 1)

    # D. contact switching
    contact_switches = int(np.sum(fc != pfc))

    if contact_switches == 1:
        r += W_SWITCH_GOOD
    elif contact_switches == 2:
        r += 0.01
    elif contact_switches >= 3:
        r -= W_SWITCH_BAD * float(contact_switches - 2)

    # E. stability
    rp2 = rr * rr + pp * pp
    r -= W_RP * rp2

    if abs(rr) > RP_LIM:
        r -= W_RP_EXTRA * (abs(rr) - RP_LIM)

    if abs(pp) > RP_LIM:
        r -= W_RP_EXTRA * (abs(pp) - RP_LIM)

    r -= W_BOUNCE * (base_vz ** 2)
    r -= W_Z_HEIGHT * (dz ** 2)

    if bz < 0.22:
        r -= 12.0 * (0.22 - bz)

    if bz > z_ref + 0.035:
        r -= 18.0 * (bz - (z_ref + 0.035))

    r -= W_SLIP * float(slip)

    # F. action regularization
    r -= W_ACT * float(np.sum(a * a))
    r -= W_SMOOTH * float(np.sum((a - pa) ** 2))

    # =========================================================
    # G. forward movement
    # =========================================================
    r += W_PROGRESS * prog

    if prog < 0.0:
        r += W_BACK * prog

    if vt > 0.0:
        r += W_V_TOWARD * vt
    else:
        r += 1.5 * vt

    # 只有真的向目标方向前进时，才给速度跟踪奖励
    if vt > 0.05:
        r += W_V_TRACKING * np.exp(-4.0 * ((vt - V_WALK_TARGET) ** 2))
    else:
        r -= 1.0 * (0.05 - vt)

    if base_x < EARLY_X_LIMIT and vt < EARLY_MIN_V:
        r -= W_EARLY_NO_FORWARD

    # =========================================================
    # H. direction / goal
    # =========================================================
    r += W_DIST_GOAL * (1.0 / (1.0 + d))

    # Center line penalty
    if training_stage == "walk_pretrain":
        r -= W_LINE * (base_y ** 2)
    else:
        # obstacle 阶段：障碍物附近允许离开中心线绕障
        if base_x < 2.0 or base_x > 4.3:
            r -= W_LINE * (base_y ** 2)
        else:
            r -= 0.05 * W_LINE * (base_y ** 2)

    r -= W_HEADING * (yaw_err ** 2)

    # =========================================================
    # I. Obstacle avoidance shaping
    # =========================================================
    if training_stage == "walk_pretrain":
        # 第 1 阶段：不进行避障 shaping
        pass

    elif training_stage == "obstacle_easy":
        # =====================================================
        # 第 2 阶段：简单避障 - finetune + pre-turn version
        #
        # 目标：
        # 1) 保留原有 walking 和基本绕障能力
        # 2) 障碍物侧边不要太贴，也不要太外
        # 3) 障碍物侧边中段开始预转向目标方向
        # 4) 通过障碍物后回到中心线并朝向目标
        # =====================================================

        # -----------------------------------------------------
        # 1. 障碍物前方：继续向前走
        # -----------------------------------------------------
        if base_x < 2.40:
            if vt > 0.06:
                r += 5.0 * vt
            else:
                r -= 2.0 * (0.06 - vt)

            # 前段轻微保持中心线
            r -= 0.15 * (base_y ** 2)

            # 离开起点后如果低速，轻微扣分
            if base_x > 0.80 and vt < 0.04:
                r -= 1.0

        # -----------------------------------------------------
        # 2. 避障准备区：轻微向 +y 引导
        # -----------------------------------------------------
        if 2.40 <= base_x < 3.20:
            target_side_y = 0.55

            r -= 1.2 * ((base_y - target_side_y) ** 2)

            if base_y > 0.20:
                r += 0.8

            if vt > 0.05:
                r += 5.0 * vt
            else:
                r -= 0.8 * (0.05 - vt)

            if min_ray < 0.75 and base_y < 0.25:
                r -= 1.5 * (0.25 - base_y)

        # -----------------------------------------------------
        # 3. 障碍物侧边通过区 + 预转向
        # -----------------------------------------------------
        if 3.20 <= base_x < 4.20:
            target_side_y = 0.60

            # 不要太贴障碍物，也不要绕得太外
            r -= 1.4 * ((base_y - target_side_y) ** 2)

            # 合理侧边通道
            if 0.35 <= base_y <= 0.90 and vt > 0.05:
                r += 2.5
                r += 6.0 * vt

            # 在侧边通道内停住，轻微扣分
            if 0.35 <= base_y <= 0.90 and vt < 0.04:
                r -= 2.0

            # 障碍物旁边停住惩罚
            if 3.00 < base_x < 4.20 and 0.35 <= base_y <= 0.90 and vt < 0.04:
                r -= 2.0

            # ⭐ 预转向：进入障碍物侧边区后就开始朝目标方向转
            if base_x > 3.20:
                r -= 1.8 * (yaw_err ** 2)

                if abs(yaw_err) < 0.35 and vt > 0.05:
                    r += 1.5

            # 绕得太外，提前扣分
            if base_y > 1.05:
                r -= 8.0 * (base_y - 1.05)

        # -----------------------------------------------------
        # 4. 通过障碍物后：继续前进、回中线、朝向目标
        # -----------------------------------------------------
        if base_x >= 4.20:
            # 通过障碍物后继续向目标方向前进
            if vt > 0.08:
                r += 6.0 * vt
            else:
                r -= 2.0 * (0.08 - vt)

            # 明确要求回到中心线
            r -= 2.2 * (base_y ** 2)

            # 身体方向朝向目标
            r -= 1.5 * (yaw_err ** 2)

            # 回到成功范围内，给奖励
            if abs(base_y) < 0.45:
                r += 3.0

                if vt > 0.05:
                    r += 1.5

            # 通过障碍物后还偏得太外，扣分
            if abs(base_y) > 0.60:
                r -= 5.0 * (abs(base_y) - 0.60)

            # x>5.0 以后，必须接近成功线范围
            if base_x > 5.00 and abs(base_y) > 0.45:
                r -= 6.0 * (abs(base_y) - 0.45)

        # -----------------------------------------------------
        # 5. 通过障碍物区域的温和中间奖励
        # -----------------------------------------------------
        if base_x > 3.80 and vt > 0.05:
            r += 1.5

        # -----------------------------------------------------
        # 6. 避障阶段整体前进奖励，防止提前停住
        # -----------------------------------------------------
        if 1.00 < base_x < 5.50:
            if vt > 0.05:
                r += 2.5 * vt
            else:
                r -= 1.0 * (0.05 - vt)

        # -----------------------------------------------------
        # 7. 通过障碍物后的额外引导奖励
        # -----------------------------------------------------
        if 4.20 < base_x < 6.70:
            if vt > 0.08:
                r += 5.0 * vt
            else:
                r -= 1.5 * (0.08 - vt)

        # -----------------------------------------------------
        # 8. 接近成功线的连续奖励
        # -----------------------------------------------------
        if base_x > 5.00 and abs(base_y) < 0.60:
            r += 0.8 * (base_x - 5.00)

        # -----------------------------------------------------
        # 9. 通过障碍物区域的奖励
        # -----------------------------------------------------
        if base_x > 3.50 and abs(base_y) < 1.10 and vt > 0.05:
            r += 1.0

    elif training_stage == "obstacle_final":
        # =====================================================
        # 第 3 阶段：最终避障
        # 恢复最终障碍物宽度，目标侧向距离提高到 y≈0.90
        # =====================================================
        in_avoid_zone = 1.70 < base_x < 4.00
        obstacle_seen = min_ray < 0.90

        if in_avoid_zone and obstacle_seen:
            target_side_y = 0.90

            r -= 1.8 * ((base_y - target_side_y) ** 2)

            if base_y < 0.70:
                r -= 8.0 * (0.70 - base_y)

            if 0.60 <= base_y <= 1.10:
                r += 2.0

                if vt > 0.08:
                    r += 4.0 * vt
                else:
                    r -= 2.5 * (0.08 - vt)

            if base_y > 1.20:
                r -= 8.0 * (base_y - 1.20)

        if 2.20 < base_x < 3.50 and min_ray < 0.65 and base_y < 0.65:
            r -= 4.0 * (0.65 - base_y)

        if 2.70 < base_x < 3.50 and min_ray < 0.50 and base_y < 0.70:
            r -= 3.0 * (0.70 - base_y)

    else:
        raise ValueError(
            f"Unknown training_stage in reward: {training_stage}"
        )

    # =========================================================
    # J. Center recovery after obstacle
    # =========================================================
    if base_x > 4.50:
        # 通过障碍物后继续辅助回中线，但不要和前面重复太重
        r -= 1.2 * (base_y ** 2)

        if abs(base_y) > 0.60:
            r -= 3.0 * (abs(base_y) - 0.60)

        if abs(base_y) < 0.35:
            r += 1.5

        if abs(base_y) < 0.45 and vt > 0.05:
            r += 1.2

        if 4.50 < base_x < 6.70:
            if vt > 0.08:
                r += 6.0 * vt
            else:
                r -= 2.0 * (0.08 - vt)

        # 身体方向朝向目标，辅助项即可
        r -= 0.8 * (yaw_err ** 2)

        if base_x > 5.00 and abs(base_y) < 0.60:
            r += 0.8 * (base_x - 5.00)

    # =========================================================
    # K. Collision penalty
    # =========================================================
    if obstacle_touch:
        r -= OBSTACLE_TOUCH_PENALTY

    if wall_touch:
        r -= WALL_TOUCH_PENALTY

    if block_touch:
        r -= BLOCK_TOUCH_PENALTY

    # =========================================================
    # L. Terminal
    # =========================================================
    if success:
        r += SUCCESS_REWARD

    if fallen:
        r -= TERMINAL_FALL_PENALTY

    return float(r)