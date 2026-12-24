# 具身智能

个人具身智能学习与手搓路线：**3D 打印硬件 + 四层理论体系 + 训练可视化**。

目标是在 ¥3–5k 预算内，从零跑通「机构设计 → 仿真 → 强化学习 → sim-to-real → 模仿学习 / VLA → 接入大模型」的完整闭环。

## 当前动手项目 · [自制四足机器狗](projects/quadruped/README.md)

优先按 Cubic Doggo 07B 做一条三自由度腿，验证后扩展为 12 自由度整机。首个应用是用语音让机器狗站起、前进两秒并停稳。

- [ ] 核对 leg1 图纸和物料报价，试打一个舵机座
- [ ] 完成单腿台架测试及负载评估
- [ ] 四足装配、标定、直行与转向
- [ ] 接入大模型，验证动作执行、断网停车与人工接管

## 机械臂、双足与人形学习路线

以下为原有学习计划，可与四足项目分开推进。

| 阶段 | 平台 | 预算 | 3D 打印 | 主要覆盖 |
|---|---|---|---|---|
| 1 | [LeRobot SO-101 机械臂](https://github.com/huggingface/lerobot) | ~$110–200 | 打印件 + 结构件 | 数据采集、模仿学习（ACT / Diffusion Policy）、VLA（SmolVLA / π0 / π0.5）、LeRobot 数据格式 |
| 2 | [Open Duck Mini](https://github.com/apirrone/Open_Duck_Mini) | ~€398 | 全 3D 打印 | 双足动力学、MuJoCo 仿真、PPO 强化学习、sim-to-real、步态生成 |
| 3 | [LeRobot Humanoid](https://github.com/huggingface/lerobot) | ~$2.6k（12-DoF 双腿，RobStride 电机） | Onshape CAD | 硬件 + Runtime + 电机参数辨识 + MJLab RL 训练 + LeRobot 部署 |
| 3（备选） | [Berkeley Humanoid Lite](https://motari.io/robots/humanoids) | <$5k（~$4.3k 实际） | 含 3D 打印摆线减速器（PLA） | 执行器设计、机构学、URDF/MJCF、RL 行走、VR 遥操作、操作任务 |

**推进顺序**

1. 先打 **SO-101 机械臂** → 学模仿学习 + VLA + LeRobot 全流程（操作类理论）。
2. 再打 **Open Duck Mini** → 学双足 RL + sim2real（运动类理论）。
3. 两条线都跑通后，上 **LeRobot Humanoid** 或 **Berkeley Humanoid Lite**，深入系统辨识、原生 RL 和整机协同。

## 四层理论体系

### 1. 基础层

- 机器人学：运动学 / 动力学、控制（MPC、iLQR、MPPI）
- 数学 / ML：线代、概率、优化；RL 基础（Sutton & Barto、Berkeley CS285 / CS224R）
- 工具：Python、Linux / Git、ROS 2

### 2. 仿真与运动控制层

- 仿真：MuJoCo（含 mjlab / MuJoCo Playground）、Isaac Lab、Genesis、PyBullet
- RL：PPO / SAC / TD3；模仿学习：BC、DAgger、GAIL
- sim-to-real：电机参数辨识、域随机化、latency / action delay 建模、观测延迟

### 3. 学习与感知层

- 3D 视觉、SLAM、点云、CLIP / SigLIP 表征
- 操作策略：ACT、Diffusion Policy、Flow Matching

### 4. 基础模型层（接大模型）

- VLA：RT-1 / RT-2、OpenVLA、π0 / π0.5、SmolVLA、GR00T N1.7
- 世界模型、VLN、数据飞轮（遥操作采集 → 训练 → 部署 → 回流）
- 对话 / 规划层：LLM 任务规划 + MCP 工具调用（参考 xiaozhi、DuckBuddy 架构）

## 训练可视化：看鸭子 / 人学走路

训练通常是 GPU 上数千并行环境，本身没有实时 3D 画面；流程是：训练时看 TensorBoard / W&B 奖励曲线，训练后或周期性评测用 MuJoCo 查看器回放。

### 1. Google DeepMind MuJoCo Playground（人形 / 四足，最省事）

仓库：<https://github.com/google-deepmind/mujoco_playground>
自带 MuJoCo Studio 网页查看器，支持 CPU 训练（macOS 可用）和 CUDA GPU 训练，也可在 [Quickstart Colab](https://colab.research.google.com/github/google-deepmind/mujoco_playground/blob/main/notebooks/quickstart.ipynb) 里直接看。

```bash
# CPU 训练（macOS 可用，nworld 调小）
uvx --default-index https://pypi.org/simple --python 3.14 "playground[rl]>=1.1" \
  train rsl_rl --env=<人形/四足环境名> --logdir=/tmp/rslrl_logs/walk --overrides='{"nworld": 64}'

# 在 MuJoCo Studio 网页查看器里回放
uvx --default-index https://pypi.org/simple --python 3.14 "playground[rl]>=1.1" \
  play rsl_rl --env=<人形/四足环境名> --resume_path=/tmp/rslrl_logs/walk
```

### 2. 鸭子学走路

**pollen-robotics/microduck_rl**（mjlab / MuJoCo Warp + PPO）
仓库：<https://github.com/pollen-robotics/microduck_rl>

```bash
# 训练（4096 环境，需要 NVIDIA GPU，约 1–2 小时）
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096

# 实时窗口看鸭子走
uv run play Mjlab-Velocity-Flat-MicroDuck --wandb-run-path <entity/project/run_id>
```

- 无 NVIDIA GPU：训练加 `--hf-jobs` 使用 Hugging Face Jobs；macOS 仅支持评估 / 回放。
- CPU MuJoCo 键盘操控：`uv run mjpython scripts/infer_policy.py --walking output.onnx`

**apirrone/Open_Duck_Playground**（Open Duck Mini 的 RL 环境）
仓库：<https://github.com/apirrone/Open_Duck_Playground>

```bash
# 训练（TensorBoard 看奖励曲线）
uv run playground/open_duck_mini_v2/runner.py --task flat_terrain_backlash --num_timesteps 300000000

# 训练完导出 ONNX 后在 MuJoCo 里看它走
uv run playground/open_duck_mini_v2/mujoco_infer.py -o <path_to_.onnx>
```

### 3. 不装环境先看演示

- **mjlab demo**（Unitree G1 人形走路）：`uvx --from mjlab --refresh demo`，或在 [Colab](https://colab.research.google.com/github/mujocolab/mjlab/blob/main/notebooks/demo.ipynb) 里看。
- **Berkeley Humanoid Lite**：RL 行走、VR 遥操作、操作任务演示视频见项目主页与论文。

## 机械臂与双足学习节奏

1. **第 1–4 周**：MuJoCo + LeRobot 仿真，跑通 CartPole / MuJoCo 环境 → 机械臂抓放模仿学习；用 MuJoCo Playground 网页查看器感受训练节奏。
2. **第 5–8 周**：打印 SO-101，采集真实数据，微调 SmolVLA / π0，接 LLM 做任务规划。
3. **第 9–16 周**：打印 Open Duck Mini，MuJoCo 里 PPO 训步态 → 真机 sim2real；加语音 / 视觉（参考 DuckBuddy 的 SenseVoice + 多模态 LLM 架构）。
4. **之后**：挑战 LeRobot Humanoid / Berkeley Humanoid Lite，完整走一遍参数辨识 + RL + 部署。

## 资源清单

### 中文系统教程

- [Datawhale dive-into-embodied-ai](https://github.com/datawhalechina/dive-into-embodied-ai)：总览 + 理论 + 实践（机械臂 / 四足 / 人形 / 移动操作）
- [Datawhale every-embodied](https://github.com/datawhalechina/every-embodied)：Python 零基础入口，含组队学习路径
- [Xbotics-Embodied-Guide](https://github.com/zhan994/Xbotics-Embodied-Guide)：10 条 4–8 周学习路线 + 开源实物导航
- Xbotics 具身智能教程 21 讲：真机 SO-101 / xLeRobot + 仿真双路径，含 SmolVLA LoRA、π0-FAST / π0.5 微调
- [Awesome Physical AI](https://github.com/natnew/awesome-physical-ai)：229 条英文资源地图；快速路径 Gymnasium → MuJoCo → LeRobot → OpenVLA

### 开源硬件与参考

- [huggingface/lerobot](https://github.com/huggingface/lerobot) — 机器人学习全栈框架（~29.5k stars）
- [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) — 3D 打印桌面机械臂
- [apirrone/Open_Duck_Mini](https://github.com/apirrone/Open_Duck_Mini) — 开源机器鸭（~4.9k stars）
- [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck) / [microduck_rl](https://github.com/pollen-robotics/microduck_rl) — $399 双足机器鸭及 RL 训练环境
- [pollen-robotics/reachy_mini](https://github.com/pollen-robotics/reachy_mini) — 桌面表情机器人 SDK（$299 起）
- [enactic/openarm](https://github.com/enactic/openarm) — 全开源人形机械臂
- [asimovinc/asimov-1](https://github.com/asimovinc/asimov-1) — 开源自制人形机器人
- [Rhoban/microban](https://github.com/Rhoban/microban) — 3D 打印 19 舵机小人形
- [78/xiaozhi-esp32](https://github.com/78/xiaozhi-esp32) — 基于 MCP 的 ESP32 语音聊天机器人
- [Animan-AI/DuckBuddy](https://github.com/Animan-AI/DuckBuddy) — 全栈开源具身小鸭（语音 / 视觉 / 多模态大模型 / 生命层）
- [fanhao375/microduck-replica](https://github.com/fanhao375/microduck-replica) — Microduck 复刻（CAD / BOM / 装配教程）
- [LuwuDynamics/xgoduck_hardware](https://github.com/LuwuDynamics/xgoduck_hardware) — XGO-Duck 3D 打印双足硬件
- [google-deepmind/mujoco_playground](https://github.com/google-deepmind/mujoco_playground) — MuJoCo 学习环境与网页查看器
- [mujocolab/mjlab](https://github.com/mujocolab/mjlab) — Isaac Lab API + MuJoCo Warp

## 机械臂与双足进度追踪

- [ ] Phase 1：MuJoCo / LeRobot 仿真与模仿学习
- [ ] Phase 2：打印并跑通 SO-101 机械臂 + VLA
- [ ] Phase 3：打印并跑通 Open Duck Mini + sim2real
- [ ] Phase 4：LeRobot Humanoid / Berkeley Humanoid Lite 进阶

## License

MIT
