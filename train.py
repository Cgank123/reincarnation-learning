"""项目 1：Gymnasium + MuJoCo + Stable-Baselines3 入门训练脚本

用法:
    python train.py                 # 默认 HalfCheetah-v5，10 万步 smoke test
    python train.py --steps 1000000
"""

import argparse
from pathlib import Path
import torch.nn as nn

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env

RESULTS_DIR = Path(__file__).resolve().parent / "训练1成果"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="HalfCheetah-v5")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--n-envs", type=int, default=4)
    args = parser.parse_args()

    train_env = make_vec_env(args.env, n_envs=args.n_envs, seed=0)
    eval_env = gym.make(args.env)

    model = PPO(
        "MlpPolicy",
        train_env,
        verbose=1,
        n_steps=512,
        tensorboard_log=str(RESULTS_DIR / "runs"),
        learning_rate=1e-4,      # ← 新增：改学习率
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(RESULTS_DIR / "logs" / "best_model"),
        log_path=str(RESULTS_DIR / "logs" / "eval"),
        eval_freq=10_000,
        n_eval_episodes=3,
        deterministic=True,
    )

    model.learn(total_timesteps=args.steps, callback=eval_cb)
    model.save(str(RESULTS_DIR / ("ppo_" + args.env.split("-")[0].lower())))
    print("训练完成，模型已保存到：", RESULTS_DIR)


if __name__ == "__main__":
    main()
