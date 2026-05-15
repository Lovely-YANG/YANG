# quad_r1/train/train_ppo.py
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import get_schedule_fn

from envs.quadruped_env import QuadrupedEnv


# =========================================================
# 训练阶段设置
# =========================================================
# 第 1 阶段：walking 预训练
# TRAINING_STAGE = "walk_pretrain"
#
# 第 2 阶段：简单避障
# TRAINING_STAGE = "obstacle_easy"
#
# 第 3 阶段：最终避障
# TRAINING_STAGE = "obstacle_final"
# =========================================================
# TRAINING_STAGE = "walk_pretrain"
TRAINING_STAGE = "obstacle_easy"
# TRAINING_STAGE = "obstacle_final"


# =========================================================
# Logger callback
# =========================================================
class ObstacleLoggerCallback(BaseCallback):
    def __init__(self, print_every_steps=40_000, verbose=0):
        super().__init__(verbose)
        self.print_every_steps = int(print_every_steps)
        self.last_print = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", None)

        if infos and len(infos) > 0:
            info = infos[0]

            if (self.num_timesteps - self.last_print) >= self.print_every_steps:
                self.last_print = self.num_timesteps

                print(
                    f"[step={self.num_timesteps}] "
                    f"stage={info.get('training_stage', None)} "
                    f"x={info.get('x', 0.0):.2f} "
                    f"y={info.get('y', 0.0):.2f} "
                    f"dist={info.get('dist', 0.0):.3f} "
                    f"progress={info.get('progress', 0.0):.4f} "
                    f"vt={info.get('v_toward', 0.0):.3f} "
                    f"z={info.get('z', 0.0):.3f} "
                    f"roll={info.get('roll', 0.0):.3f} "
                    f"pitch={info.get('pitch', 0.0):.3f} "
                    f"yaw={info.get('yaw', 0.0):.3f} "
                    f"air_legs={info.get('air_legs', None)} "
                    f"base_vz={info.get('base_vz', 0.0):.3f} "
                    f"slip={info.get('slip', 0.0):.3f} "
                    f"contact={info.get('contact', None)} "
                    f"success={info.get('success', None)} "
                    f"radius={info.get('success_by_radius', None)} "
                    f"line={info.get('success_by_line', None)} "
                    f"fallen={info.get('fallen', None)} "
                    f"stuck={info.get('stuck', None)} "
                    f"obs_touch={info.get('obstacle_touch', None)} "
                    f"wall={info.get('wall_touch', None)} "
                    f"block={info.get('block_touch', None)} "
                    f"min_ray={info.get('min_ray', None)} "
                    f"ray={info.get('ray', None)}"
                )

        return True


# =========================================================
# Save model + VecNormalize callback
# 每 50,000 steps 保存 zip 和 pkl
# =========================================================
class SaveModelAndVecNormalizeCallback(BaseCallback):
    def __init__(self, save_path, save_freq=50_000, prefix="model", verbose=1):
        super().__init__(verbose)

        self.save_path = save_path
        self.save_freq = int(save_freq)
        self.prefix = str(prefix)
        self.last_save_step = 0

        os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if (self.num_timesteps - self.last_save_step) >= self.save_freq:
            self.last_save_step = self.num_timesteps

            model_path = os.path.join(
                self.save_path,
                f"{self.prefix}_model_step_{self.num_timesteps}.zip"
            )

            vecnorm_path = os.path.join(
                self.save_path,
                f"{self.prefix}_vecnormalize_step_{self.num_timesteps}.pkl"
            )

            self.model.save(model_path)

            try:
                vec_env = self.model.get_env()
                vec_env.save(vecnorm_path)
            except Exception as e:
                print(f"[WARNING] VecNormalize save failed: {e}")

            if self.verbose:
                print("\n====================================")
                print("INTERMEDIATE MODEL SAVED")
                print(f"stage   = {self.prefix}")
                print(f"step    = {self.num_timesteps}")
                print(f"model   = {model_path}")
                print(f"vecnorm = {vecnorm_path}")
                print("====================================\n")

        return True


def make_env(render=False, training_stage="walk_pretrain"):
    def _init():
        env = QuadrupedEnv(
            render=render,
            training_stage=training_stage,
        )
        env = Monitor(env)
        return env

    return _init


def main():
    # =========================================================
    # 1. Save paths
    # =========================================================
    models_dir = r"D:\PythonProject2\quad_r1\models"
    logs_dir = os.path.join(
        r"D:\PythonProject2\quad_r1",
        f"logs_{TRAINING_STAGE}"
    )

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    # =========================================================
    # 2. Stage-specific paths
    # =========================================================

    # 第 1 阶段 walking 模型
    # 这里用你已经训练成功的 walking 模型路径
    walk_model_path = r"D:\PythonProject2\quad_r1\models\第六次和第四次第五次一样\obstacle_easy_model_step_1551473.zip"

    walk_vecnorm_path = r"D:\PythonProject2\quad_r1\models\第六次和第四次第五次一样\obstacle_easy_vecnormalize_step_1551473.pkl"

    # 第 2 阶段 easy obstacle 输出
    easy_model_path = os.path.join(
        models_dir,
        "ppo_obstacle_easy_final.zip"
    )

    easy_vecnorm_path = os.path.join(
        models_dir,
        "vecnormalize_obstacle_easy.pkl"
    )

    # 第 3 阶段 final obstacle 输出
    final_obstacle_model_path = os.path.join(
        models_dir,
        "ppo_obstacle_final_final.zip"
    )

    final_obstacle_vecnorm_path = os.path.join(
        models_dir,
        "vecnormalize_obstacle_final.pkl"
    )

    # =========================================================
    # 3. Create env
    # =========================================================
    env = DummyVecEnv([
        make_env(
            render=False,
            training_stage=TRAINING_STAGE,
        )
    ])

    # =========================================================
    # 4. VecNormalize + PPO model
    # =========================================================

    if TRAINING_STAGE == "walk_pretrain":
        # =====================================================
        # 第 1 阶段：从头训练带 ray 输入的 walking 模型
        # 如果你已经有成功 walking 模型，可以不跑这个阶段
        # =====================================================
        print("====================================")
        print("STAGE 1: WALK PRETRAIN")
        print("Training from scratch with ray observation.")
        print("Red obstacle is moved far away.")
        print("====================================")

        env = VecNormalize(
            env,
            norm_obs=True,
            norm_reward=False,
            clip_obs=10.0,
        )

        env.training = True
        env.norm_reward = False

        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=1e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=8,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.001,
            vf_coef=0.5,
            max_grad_norm=0.5,
            verbose=1,
            tensorboard_log=logs_dir,
            device="auto",
        )

        total_steps = 1_000_000

        final_model_path = walk_model_path
        final_vecnorm_path = walk_vecnorm_path

        save_prefix = "walk_ray_pretrain"
        tb_log_name = "PPO_walk_ray_pretrain"

    elif TRAINING_STAGE == "obstacle_easy":
        # =====================================================
        # 第 2 阶段：加载 walking 模型，训练简单避障
        # 环境：obstacle_easy
        # 障碍物较窄，reward 目标 y≈0.65
        # =====================================================
        print("====================================")
        print("STAGE 2: EASY OBSTACLE")
        print("Loading walk pretrain model.")
        print("Training easy obstacle avoidance.")
        print("====================================")

        if not os.path.exists(walk_model_path):
            raise FileNotFoundError(
                f"Walk pretrain model not found:\n{walk_model_path}"
            )

        if not os.path.exists(walk_vecnorm_path):
            raise FileNotFoundError(
                f"Walk pretrain VecNormalize not found:\n{walk_vecnorm_path}"
            )

        env = VecNormalize.load(walk_vecnorm_path, env)
        env.training = True
        env.norm_reward = False

        model = PPO.load(
            walk_model_path,
            env=env,
            device="auto",
            tensorboard_log=logs_dir,
        )

        # 第二阶段学习率较小，避免破坏 walking
        new_lr = 2e-5
        model.learning_rate = new_lr
        model.lr_schedule = get_schedule_fn(new_lr)

        total_steps = 1_000_000

        final_model_path = easy_model_path
        final_vecnorm_path = easy_vecnorm_path

        save_prefix = "obstacle_easy"
        tb_log_name = "PPO_obstacle_easy"

    elif TRAINING_STAGE == "obstacle_final":
        # =====================================================
        # 第 3 阶段：加载 easy obstacle 模型，训练最终避障
        # 环境：obstacle_final
        # 障碍物恢复最终宽度，reward 目标 y≈0.90
        # =====================================================
        print("====================================")
        print("STAGE 3: FINAL OBSTACLE")
        print("Loading easy obstacle model.")
        print("Training final obstacle avoidance.")
        print("====================================")

        if not os.path.exists(easy_model_path):
            raise FileNotFoundError(
                f"Easy obstacle model not found:\n{easy_model_path}"
            )

        if not os.path.exists(easy_vecnorm_path):
            raise FileNotFoundError(
                f"Easy obstacle VecNormalize not found:\n{easy_vecnorm_path}"
            )

        env = VecNormalize.load(easy_vecnorm_path, env)
        env.training = True
        env.norm_reward = False

        model = PPO.load(
            easy_model_path,
            env=env,
            device="auto",
            tensorboard_log=logs_dir,
        )

        # 第三阶段再小一点，防止破坏已经学到的绕行能力
        new_lr = 2e-5
        model.learning_rate = new_lr
        model.lr_schedule = get_schedule_fn(new_lr)

        total_steps = 300_000

        final_model_path = final_obstacle_model_path
        final_vecnorm_path = final_obstacle_vecnorm_path

        save_prefix = "obstacle_final"
        tb_log_name = "PPO_obstacle_final"

    else:
        raise ValueError(
            "TRAINING_STAGE must be "
            "'walk_pretrain', 'obstacle_easy', or 'obstacle_final'."
        )

    # =========================================================
    # 5. Callbacks
    # =========================================================
    logger_cb = ObstacleLoggerCallback(
        print_every_steps=40_000,
    )

    save_cb = SaveModelAndVecNormalizeCallback(
        save_path=models_dir,
        save_freq=50_000,
        prefix=save_prefix,
        verbose=1,
    )

    # =========================================================
    # 6. Train
    # =========================================================
    model.learn(
        total_timesteps=total_steps,
        callback=[logger_cb, save_cb],
        progress_bar=True,
        reset_num_timesteps=(TRAINING_STAGE == "walk_pretrain"),
        tb_log_name=tb_log_name,
    )

    # =========================================================
    # 7. Save final model and VecNormalize
    # =========================================================
    model.save(final_model_path)
    print("Saved final model:", final_model_path)

    env.save(final_vecnorm_path)
    print("Saved final VecNormalize:", final_vecnorm_path)

    env.close()


if __name__ == "__main__":
    main()