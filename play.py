"""回放训练好的 HalfCheetah 策略。

用法:
    python play.py                 # 只算回报，不弹窗
    python play.py --render        # 弹窗看它跑
"""

import argparse

import gymnasium as gym
from stable_baselines3 import PPO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="训练1成果/ppo_halfcheetah.zip")
    parser.add_argument("--env", default="HalfCheetah-v5")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--render", action="store_true", help="弹窗可视化")
    args = parser.parse_args()

    render_mode = "human" if args.render else None
    env = gym.make(args.env, render_mode=render_mode)
    model = PPO.load(args.model)

    for ep in range(args.episodes):
        obs, info = env.reset()
        done = False
        total = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        print(f"第 {ep + 1} 局：回报 {total:.2f}")

    env.close()


if __name__ == "__main__":
    main()
