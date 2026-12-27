# 具身智能入门实践

从零跑通一个具身智能基础项目：**MuJoCo 物理仿真 + Gymnasium 环境接口 + Stable-Baselines3（PPO）**，在 HalfCheetah（2D 半猎豹）上学习连续控制。

## 目录结构

```
.
├── train.py                  # 训练脚本：PPO + TensorBoard + EvalCallback
├── play.py                   # 加载模型回放 / 评测
├── requirements.txt          # Python 依赖
├── docs/                     # 学习文档
│   ├── 具身智能入门指南.md      # 项目选型、硬件要求、分阶段路线、文档入口
│   ├── 具身智能社区指南.md      # 中文 / 英文社区与开源资源
│   └── 常用命令.md              # 训练、TensorBoard、回放命令速查
├── 实验笔记/                  # 实验记录（Obsidian）
├── 训练1成果/                 # 本项目训练产物（模型、TensorBoard、评测）
└── logs/                     # rl_zoo3 调参实验输出
```

> `.venv/`、`__pycache__/`、`MUJOCO_LOG.TXT` 等已通过 `.gitignore` 排除，不入库。

## 快速开始

环境：Python 3.12（3.10–3.12 均可）

```powershell
# 1. 创建虚拟环境并安装依赖
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. 训练（结果写入 训练1成果\）
python train.py --steps 1000000

# 3. 查看 TensorBoard 曲线
python -m tensorboard.main --logdir 训练1成果\runs

# 4. 回放模型（弹窗渲染需要支持 OpenGL 的显卡驱动）
python play.py --render
```

更多命令见 [docs/常用命令.md](docs/常用命令.md)。

## 文档

- [具身智能入门指南.md](docs/具身智能入门指南.md)：项目选型、硬件要求、分阶段路线、技术文档入口、常见坑
- [具身智能社区指南.md](docs/具身智能社区指南.md)：中英文社区与开源资源入口
- [常用命令.md](docs/常用命令.md)：训练、TensorBoard、回放命令速查

## 训练产物说明

| 路径 | 内容 |
|------|------|
| `训练1成果/ppo_halfcheetah.zip` | 当前模型权重 |
| `训练1成果/ppo_halfcheetah_1M.zip` | 1M 步基线模型 |
| `训练1成果/runs/` | TensorBoard 事件文件（按 PPO_1、PPO_2… 区分每次训练） |
| `训练1成果/logs/` | EvalCallback 的评测数据与 best_model |
| `logs/ppo/` | rl_zoo3 调参实验输出（模型、config.yml、vecnormalize.pkl 等） |
