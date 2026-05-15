# quad_r1/envs/quadruped_env.py
import os
import gymnasium as gym
from gymnasium import spaces
import pybullet as p
import pybullet_data
import numpy as np
import time

from rewards.reward import compute_reward
from controllers.pd_controller import pd_position_control


class QuadrupedEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 240}

    def __init__(
        self,
        render: bool = False,
        training_stage: str = "obstacle_easy",
    ):
        super().__init__()

        self.render_mode = bool(render)

        # =====================================================
        # Training stage
        # walk_pretrain  : 第 1 阶段，红色障碍物放远，只训练 walking
        # obstacle_easy  : 第 2 阶段，简单避障，障碍物较窄
        # obstacle_final : 第 3 阶段，最终避障，恢复最终障碍物宽度
        # =====================================================
        if training_stage not in ["walk_pretrain", "obstacle_easy", "obstacle_final"]:
            raise ValueError(
                f"Unknown training_stage: {training_stage}. "
                "Use 'walk_pretrain', 'obstacle_easy', or 'obstacle_final'."
            )

        self.training_stage = training_stage

        if self.render_mode:
            p.connect(p.GUI)
        else:
            p.connect(p.DIRECT)

        # =========================
        # PyBullet basic settings
        # =========================
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.8)

        self.sim_hz = 240.0
        self.sim_dt = 1.0 / self.sim_hz
        p.setTimeStep(self.sim_dt)

        p.setPhysicsEngineParameter(
            numSolverIterations=120,
            numSubSteps=2,
            fixedTimeStep=self.sim_dt,
        )

        self.sim_steps_per_action = 8
        self.action_dt = self.sim_steps_per_action * self.sim_dt

        # =========================
        # Ground
        # =========================
        self.plane = p.loadURDF("plane.urdf")

        # =========================
        # Obstacle course variables
        # =========================
        self.obstacle_ids = []
        self.wall_ids = []
        self.inner_obstacle_ids = []
        self.goal_vis_id = None

        self.obstacle_level = 1

        # =========================
        # Robot path
        # =========================
        self.urdf_path = (
            r"C:\Users\knuser\Desktop\사족보행 로봇\四足机器人\URDF"
            r"\dogrobot_description\urdf\dogrobot_description.urdf"
        )

        if not os.path.exists(self.urdf_path):
            raise FileNotFoundError(f"URDF not found:\n{self.urdf_path}")

        # =========================
        # Initial robot pose
        # =========================
        self.base_init_euler = [0.0, 0.0, 0.0]
        self.base_init_quat = p.getQuaternionFromEuler(self.base_init_euler)

        start_pos = [0.0, 0.0, 0.38]

        self.robot = p.loadURDF(
            self.urdf_path,
            start_pos,
            self.base_init_quat,
            useFixedBase=False,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
        )

        p.resetBasePositionAndOrientation(
            self.robot,
            start_pos,
            self.base_init_quat,
        )
        p.resetBaseVelocity(self.robot, [0, 0, 0], [0, 0, 0])

        # =========================
        # Joint mapping
        # =========================
        self.joint_name_to_id = {}
        self.link_name_to_id = {}

        for i in range(p.getNumJoints(self.robot)):
            info = p.getJointInfo(self.robot, i)
            joint_name = info[1].decode("utf-8")
            link_name = info[12].decode("utf-8")
            self.joint_name_to_id[joint_name] = i
            self.link_name_to_id[link_name] = i
            print(f"[JOINT] {i}: joint={joint_name}, link={link_name}")

        self.FR_joints = [
            self.joint_name_to_id["joint_FR_leg_1"],
            self.joint_name_to_id["joint_FR_leg_2"],
            self.joint_name_to_id["joint_FR_leg_3"],
        ]

        self.FL_joints = [
            self.joint_name_to_id["joint_FL_leg_1"],
            self.joint_name_to_id["joint_FL_leg_2"],
            self.joint_name_to_id["joint_FL_leg_3"],
        ]

        self.RR_joints = [
            self.joint_name_to_id["joint_RR_leg_1"],
            self.joint_name_to_id["joint_RR_leg_2"],
            self.joint_name_to_id["joint_RR_leg_3"],
        ]

        self.RL_joints = [
            self.joint_name_to_id["joint_RL_leg_1"],
            self.joint_name_to_id["joint_RL_leg_2"],
            self.joint_name_to_id["joint_RL_leg_3"],
        ]

        # 顺序: FR, FL, RR, RL
        self.legs = [
            self.FR_joints,
            self.FL_joints,
            self.RR_joints,
            self.RL_joints,
        ]

        self.all_joint_ids = [j for leg in self.legs for j in leg]
        self.n_joints = len(self.all_joint_ids)

        # =========================
        # Foot / toe handling
        # =========================
        self.toe_link_ids = [
            self.link_name_to_id["link_FR_leg_calf"],
            self.link_name_to_id["link_FL_leg_calf"],
            self.link_name_to_id["link_RR_leg_calf"],
            self.link_name_to_id["link_RL_leg_calf"],
        ]

        self.toe_joint_ids = []

        # =========================
        # Control params
        # =========================
        self.kp = 70.0
        self.kd = 4.0
        self.max_force = 120.0

        # =========================
        # Joint limits
        # =========================
        self.hip_limit = (-0.6, 0.6)
        self.upper_limit = (-1.0, 1.0)
        self.lower_limit = (-1.6, 0.2)

        # =========================
        # Stand pose
        # 顺序: FR, FL, RR, RL ; each leg [hip, thigh, calf]
        # =========================
        hip_fr = 0.0
        hip_fl = 0.0
        hip_rr = 0.0
        hip_rl = 0.0

        upper = 0.2
        lower = 0.0

        self.stand_q = np.array(
            [
                hip_fr, upper, lower,
                hip_fl, upper, lower,
                hip_rr, upper, lower,
                hip_rl, upper, lower,
            ],
            dtype=np.float32,
        )

        self._stand_q_list = self.stand_q.tolist()

        # =========================
        # Action space
        # =========================
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_joints,),
            dtype=np.float32,
        )

        # PPO 直接控制关节修正幅度
        # hip 稍大，用于第二/三阶段侧向绕障
        self.action_scale = np.array([0.08, 0.14, 0.18] * 4, dtype=np.float32)

        # =========================
        # Task params
        # =========================
        self.z_ref = 0.38
        self.roll_pitch_limit = 1.2
        self.z_min_terminate = 0.20

        # =====================================================
        # Final goal only
        # 三个阶段目标点保持一致
        # =====================================================
        self.goal_xy = np.array([7.00, 0.00], dtype=np.float32)
        self.goal_radius = 0.35

        self.final_success_x = 6.70
        self.final_y_tolerance = 0.45

        self.max_episode_steps = 1500
        self.step_count = 0
        self.prev_foot_contact = np.array([1, 1, 1, 1], dtype=np.int32)

        # cache
        self.prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self.prev_dist = 0.0
        self.ep_return = 0.0
        self.ep_len = 0

        self.stuck_count = 0
        self.stuck_limit = 400
        self.stuck_progress_eps = 0.0005
        self.stuck_penalty = 25.0

        # =====================================================
        # Ray-based obstacle sensing
        # 三个阶段都保留 ray 输入，保证 observation 维度不变
        # =====================================================
        self.ray_length = 1.60
        self.ray_angles = np.deg2rad([-45, -25, 0, 25, 45]).astype(np.float32)
        self.ray_hit_fraction = np.ones(len(self.ray_angles), dtype=np.float32)

        # =========================
        # Observation
        # 12 joints -> pos+vel = 24
        # base_pos(3) + base_quat(4) + base_lin(3) + base_ang(3)
        # goal_rel(2)
        # ray_obs(5)
        # total = 44
        # =========================
        self.obs_dim = 24 + 3 + 4 + 3 + 3 + 2 + len(self.ray_angles)
        obs_high = np.ones(self.obs_dim, dtype=np.float32) * 10.0
        self.observation_space = spaces.Box(-obs_high, obs_high, dtype=np.float32)

        # =========================
        # Initialize
        # =========================
        self._disable_all_motors()
        self._reset_joints(self.stand_q)

        self._create_obstacle_course()
        self._spawn_goal_marker()

    # =========================================================
    # Obstacle utilities
    # =========================================================
    def _create_box_obstacle(self, pos, size, color, name="obstacle", yaw=0.0):
        half_extents = [
            size[0] / 2.0,
            size[1] / 2.0,
            size[2] / 2.0,
        ]

        col_id = p.createCollisionShape(
            shapeType=p.GEOM_BOX,
            halfExtents=half_extents,
        )

        vis_id = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=color,
        )

        body_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=pos,
            baseOrientation=p.getQuaternionFromEuler([0, 0, yaw]),
        )

        self.obstacle_ids.append(body_id)

        if name == "wall":
            self.wall_ids.append(body_id)
        else:
            self.inner_obstacle_ids.append(body_id)

        return body_id

    def _create_obstacle_course(self):
        """
        walk_pretrain:
            红色障碍物放到 x=20，不阻挡 walking 预训练。

        obstacle_easy:
            红色障碍物放到 x=3.20，但宽度较小，用于简单避障训练。

        obstacle_final:
            红色障碍物放到 x=3.20，并恢复最终宽度，用于最终避障训练。
        """
        for body_id in self.obstacle_ids:
            try:
                p.removeBody(body_id)
            except Exception:
                pass

        self.obstacle_ids = []
        self.wall_ids = []
        self.inner_obstacle_ids = []

        wall_color = [0.35, 0.35, 0.35, 1.0]
        block_color = [0.75, 0.10, 0.08, 1.0]

        # =========================
        # 两侧灰色长墙
        # =========================
        wall_length = 7.5
        wall_width = 0.12
        wall_height = 0.28

        wall_center_x = 3.75
        wall_y = 1.80

        self._create_box_obstacle(
            pos=[wall_center_x, wall_y, wall_height / 2.0],
            size=[wall_length, wall_width, wall_height],
            color=wall_color,
            name="wall",
            yaw=0.0,
        )

        self._create_box_obstacle(
            pos=[wall_center_x, -wall_y, wall_height / 2.0],
            size=[wall_length, wall_width, wall_height],
            color=wall_color,
            name="wall",
            yaw=0.0,
        )

        # =========================
        # 中间红色小方块障碍物
        # =========================
        if self.training_stage == "walk_pretrain":
            # 第 1 阶段：walking 预训练
            # 保留 ray 输入，但红色障碍物放远，不阻挡机器人
            block_size = [0.25, 0.45, 0.45]
            block_positions = [
                [20.00, 0.00, block_size[2] / 2.0],
            ]

        elif self.training_stage == "obstacle_easy":
            # 第 2 阶段：简单避障
            # 红色障碍物较窄，先让机器人学会绕过去
            block_size = [0.25, 0.45, 0.45]
            block_positions = [
                [3.20, 0.00, block_size[2] / 2.0],
            ]

        elif self.training_stage == "obstacle_final":
            # 第 3 阶段：最终避障
            # 恢复最终障碍物宽度
            block_size = [0.28, 0.70, 0.45]
            block_positions = [
                [3.20, 0.00, block_size[2] / 2.0],
            ]

        else:
            raise ValueError(
                f"Unknown training_stage: {self.training_stage}. "
                "Use 'walk_pretrain', 'obstacle_easy', or 'obstacle_final'."
            )

        n_blocks = int(self.obstacle_level)

        for i in range(min(n_blocks, len(block_positions))):
            self._create_box_obstacle(
                pos=block_positions[i],
                size=block_size,
                color=block_color,
                name="block",
                yaw=0.0,
            )

    def get_obstacle_collision(self):
        obstacle_touch = False
        wall_touch = False
        block_touch = False

        for obs_id in self.obstacle_ids:
            cps = p.getContactPoints(bodyA=self.robot, bodyB=obs_id)

            if len(cps) > 0:
                obstacle_touch = True

                if obs_id in self.wall_ids:
                    wall_touch = True

                if obs_id in self.inner_obstacle_ids:
                    block_touch = True

        return obstacle_touch, wall_touch, block_touch

    def get_ray_observation(self):
        base_pos, base_orn = p.getBasePositionAndOrientation(self.robot)
        _, _, yaw = p.getEulerFromQuaternion(base_orn)

        ray_from = []
        ray_to = []

        start_z = 0.22

        for a in self.ray_angles:
            ray_yaw = yaw + float(a)

            start = [
                float(base_pos[0]),
                float(base_pos[1]),
                start_z,
            ]

            end = [
                float(base_pos[0] + self.ray_length * np.cos(ray_yaw)),
                float(base_pos[1] + self.ray_length * np.sin(ray_yaw)),
                start_z,
            ]

            ray_from.append(start)
            ray_to.append(end)

        results = p.rayTestBatch(ray_from, ray_to)

        ray_obs = []

        for r in results:
            hit_body_id = r[0]
            hit_fraction = r[2]

            if hit_body_id in self.obstacle_ids:
                ray_obs.append(float(hit_fraction))
            else:
                ray_obs.append(1.0)

        self.ray_hit_fraction = np.asarray(ray_obs, dtype=np.float32)

        return self.ray_hit_fraction.copy()

    # =========================================================
    # Utilities
    # =========================================================
    def _disable_all_motors(self):
        for j in range(p.getNumJoints(self.robot)):
            p.setJointMotorControl2(
                self.robot,
                j,
                controlMode=p.VELOCITY_CONTROL,
                force=0,
            )

    def _reset_joints(self, q):
        for idx, jid in enumerate(self.all_joint_ids):
            p.resetJointState(self.robot, jid, float(q[idx]), 0.0)

    def _clip_to_limits(self, q):
        q = np.asarray(q, dtype=np.float32).copy()

        for i in range(self.n_joints):
            j = i % 3

            if j == 0:
                lo, hi = self.hip_limit
            elif j == 1:
                lo, hi = self.upper_limit
            else:
                lo, hi = self.lower_limit

            q[i] = np.clip(q[i], lo, hi)

        return q

    def _lock_toes(self):
        return

    def _get_contacts_once(self):
        return p.getContactPoints(bodyA=self.robot, bodyB=self.plane)

    def get_foot_contacts_and_body_touch(self):
        cps = self._get_contacts_once()
        toe_set = set(self.toe_link_ids)
        foot_contact = np.zeros(4, dtype=np.bool_)

        body_touch = False

        for c in cps:
            linkA = c[3]

            if linkA == -1:
                body_touch = True
                continue

            if linkA in toe_set:
                for k, lid in enumerate(self.toe_link_ids):
                    if linkA == lid:
                        foot_contact[k] = True
                        break

        return foot_contact, body_touch

    def get_foot_velocities(self):
        vels = []

        for link_id in self.toe_link_ids:
            ls = p.getLinkState(
                self.robot,
                link_id,
                computeLinkVelocity=1,
                computeForwardKinematics=True,
            )
            vels.append(ls[6])

        return np.asarray(vels, dtype=np.float32)

    # =========================================================
    # Goal marker
    # =========================================================
    def _spawn_goal_marker(self):
        if not self.render_mode:
            return

        if self.goal_vis_id is not None:
            try:
                p.removeBody(self.goal_vis_id)
            except Exception:
                pass
            self.goal_vis_id = None

        try:
            visual_id = p.createVisualShape(
                shapeType=p.GEOM_SPHERE,
                radius=0.08,
                rgbaColor=[0.0, 1.0, 0.0, 0.8],
            )

            self.goal_vis_id = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=visual_id,
                basePosition=[
                    float(self.goal_xy[0]),
                    float(self.goal_xy[1]),
                    0.08,
                ],
                baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            )

        except Exception as e:
            print("[WARNING] goal marker create failed:", e)
            self.goal_vis_id = None

    # =========================================================
    # Observation
    # =========================================================
    def _get_obs(self):
        js = p.getJointStates(self.robot, self.all_joint_ids)

        obs = []

        for s in js:
            obs.append(s[0])
            obs.append(s[1])

        base_pos, base_orn = p.getBasePositionAndOrientation(self.robot)
        base_lin, base_ang = p.getBaseVelocity(self.robot)

        obs.extend(base_pos)
        obs.extend(base_orn)
        obs.extend(base_lin)
        obs.extend(base_ang)

        rel = self.goal_xy - np.array(
            [base_pos[0], base_pos[1]],
            dtype=np.float32,
        )
        obs.extend(rel.tolist())

        ray_obs = self.get_ray_observation()
        obs.extend(ray_obs.tolist())

        return np.asarray(obs, dtype=np.float32)

    # =========================================================
    # Reset
    # =========================================================
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._create_obstacle_course()

        p.resetBasePositionAndOrientation(
            self.robot,
            [0.0, 0.0, self.z_ref],
            self.base_init_quat,
        )

        p.resetBaseVelocity(self.robot, [0, 0, 0], [0, 0, 0])

        self.goal_xy = np.array([7.00, 0.00], dtype=np.float32)
        self._spawn_goal_marker()

        self._disable_all_motors()
        self._reset_joints(self.stand_q)

        self.stuck_count = 0

        stabilize_steps = 80 if self.render_mode else 120
        stand_list = self._stand_q_list

        for _ in range(stabilize_steps):
            self._lock_toes()

            pd_position_control(
                self.robot,
                self.all_joint_ids,
                stand_list,
                kp=self.kp,
                kd=self.kd,
                max_force=self.max_force,
            )

            p.stepSimulation()

            if self.render_mode:
                time.sleep(self.sim_dt)

        base_pos, _ = p.getBasePositionAndOrientation(self.robot)

        dist = float(
            np.linalg.norm(
                self.goal_xy - np.array(
                    [base_pos[0], base_pos[1]],
                    dtype=np.float32,
                )
            )
        )

        self.prev_dist = dist
        self.prev_action = np.zeros_like(self.prev_action)

        foot_contact, _ = self.get_foot_contacts_and_body_touch()
        self.prev_foot_contact = foot_contact.astype(np.int32)

        self.ep_return = 0.0
        self.ep_len = 0
        self.step_count = 0

        self.ray_hit_fraction = np.ones(len(self.ray_angles), dtype=np.float32)

        return self._get_obs(), {}

    # =========================================================
    # Step
    # =========================================================
    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        q_cmd = self.stand_q + self.action_scale * action
        q_cmd = self._clip_to_limits(q_cmd)
        q_cmd_list = q_cmd.tolist()

        for _ in range(self.sim_steps_per_action):
            self._lock_toes()

            pd_position_control(
                self.robot,
                self.all_joint_ids,
                q_cmd_list,
                kp=self.kp,
                kd=self.kd,
                max_force=self.max_force,
            )

            p.stepSimulation()

            if self.render_mode:
                time.sleep(self.sim_dt)

        base_pos, base_orn = p.getBasePositionAndOrientation(self.robot)
        base_lin, base_ang = p.getBaseVelocity(self.robot)

        _, base_init_inv = p.invertTransform([0, 0, 0], self.base_init_quat)

        _, orn_error = p.multiplyTransforms(
            [0, 0, 0],
            base_init_inv,
            [0, 0, 0],
            base_orn,
        )

        roll, pitch, yaw = p.getEulerFromQuaternion(orn_error)

        foot_contact, touched = self.get_foot_contacts_and_body_touch()
        foot_vel = self.get_foot_velocities()

        toe_heights = []

        for link_id in self.toe_link_ids:
            ls = p.getLinkState(
                self.robot,
                link_id,
                computeForwardKinematics=True,
            )
            toe_heights.append(ls[0][2])

        toe_heights = np.asarray(toe_heights, dtype=np.float32)

        obstacle_touch, wall_touch, block_touch = self.get_obstacle_collision()

        pos_xy = np.array([base_pos[0], base_pos[1]], dtype=np.float32)
        dist = float(np.linalg.norm(self.goal_xy - pos_xy))

        progress = float(self.prev_dist - dist)
        self.prev_dist = dist

        if progress < self.stuck_progress_eps:
            self.stuck_count += 1
        else:
            self.stuck_count = 0

        stuck = self.stuck_count >= self.stuck_limit

        rel = self.goal_xy - pos_xy
        rel_norm = float(np.linalg.norm(rel) + 1e-6)
        dir_xy = rel / rel_norm

        v_toward = float(
            np.dot(
                np.array(base_lin[:2], dtype=np.float32),
                dir_xy,
            )
        )

        base_y = float(base_pos[1])
        base_vz = float(base_lin[2])
        goal_dx = float(rel[0])
        goal_dy = float(rel[1])

        fc = foot_contact.astype(bool)

        slip = 0.0
        if np.any(fc):
            vxy = np.asarray(foot_vel, dtype=np.float32)[fc, :2]
            slip = float(np.sum(np.linalg.norm(vxy, axis=1)))

        air_legs = 4 - int(np.sum(fc))

        # =========================
        # Success condition
        # =========================
        success_by_radius = dist < self.goal_radius

        success_by_line = (
            pos_xy[0] >= self.final_success_x
            and abs(float(pos_xy[1])) <= self.final_y_tolerance
        )

        success = bool(success_by_radius or success_by_line)

        fallen = (
            (abs(roll) > self.roll_pitch_limit)
            or (abs(pitch) > self.roll_pitch_limit)
            or (base_pos[2] < self.z_min_terminate)
            or bool(touched)
        )

        # block_touch 不终止，只在 reward 中扣分
        terminated = bool(success or fallen or stuck)

        self.step_count += 1
        truncated = bool(self.step_count >= self.max_episode_steps)

        reward = compute_reward(
            progress=progress,
            dist=dist,
            v_toward=v_toward,
            base_z=float(base_pos[2]),
            base_vz=base_vz,
            base_y=base_y,
            base_x=float(pos_xy[0]),
            roll=float(roll),
            pitch=float(pitch),
            yaw=float(yaw),
            goal_dx=goal_dx,
            goal_dy=goal_dy,
            z_ref=float(self.z_ref),
            action=action,
            prev_action=self.prev_action,
            slip=slip,
            air_legs=air_legs,
            foot_contact=foot_contact.astype(np.int32),
            prev_foot_contact=self.prev_foot_contact.astype(np.int32),
            toe_heights=toe_heights,
            success=bool(success),
            fallen=bool(fallen),
            step_count=self.step_count,
            obstacle_touch=bool(obstacle_touch),
            wall_touch=bool(wall_touch),
            block_touch=bool(block_touch),
            min_ray=float(np.min(self.ray_hit_fraction)),
            training_stage=self.training_stage,
        )

        # 超时没有成功，强扣分
        if truncated and not success:
            reward -= 800.0

        if stuck:
            reward -= self.stuck_penalty

        self.prev_action = action.copy()
        self.prev_foot_contact = foot_contact.astype(np.int32).copy()

        self.ep_return += float(reward)
        self.ep_len += 1

        ray_obs = self.ray_hit_fraction.tolist()

        info = {
            "dist": dist,
            "progress": progress,
            "v_toward": v_toward,

            "success": bool(success),
            "success_by_radius": bool(success_by_radius),
            "success_by_line": bool(success_by_line),

            "fallen": bool(fallen),
            "stuck": bool(stuck),
            "stuck_count": int(self.stuck_count),

            "touched": bool(touched),
            "obstacle_touch": bool(obstacle_touch),
            "wall_touch": bool(wall_touch),
            "block_touch": bool(block_touch),

            "z": float(base_pos[2]),
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
            "base_vz": float(base_vz),

            "slip": float(slip),
            "air_legs": int(air_legs),
            "contact": foot_contact.astype(int).tolist(),
            "toe_heights": toe_heights.tolist(),

            "ray": ray_obs,
            "min_ray": float(np.min(self.ray_hit_fraction)),

            "x": float(pos_xy[0]),
            "y": float(pos_xy[1]),

            "training_stage": self.training_stage,
        }

        if terminated or truncated:
            info["episode"] = {
                "r": float(self.ep_return),
                "l": int(self.ep_len),
            }
            info["is_success"] = bool(success)
            info["final_dist"] = float(dist)

            print(
                f"[EP END] stage={self.training_stage}, "
                f"success={success}, "
                f"radius={success_by_radius}, line={success_by_line}, "
                f"pos=({pos_xy[0]:.2f}, {pos_xy[1]:.2f}), "
                f"dist={dist:.2f}, "
                f"stuck={stuck}, fallen={fallen}, truncated={truncated}, "
                f"obstacle_touch={obstacle_touch}, "
                f"wall_touch={wall_touch}, "
                f"block_touch={block_touch}, "
                f"min_ray={float(np.min(self.ray_hit_fraction)):.2f}"
            )

        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self, mode="human"):
        pass

    def close(self):
        try:
            p.disconnect()
        except Exception:
            pass