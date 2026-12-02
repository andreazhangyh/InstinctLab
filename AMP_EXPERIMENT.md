# 接触力地形 AMP（amp-omniretarget）

使用物理采集时的 48-body / 49-collider G1、配套固定箱体与实测运动/接触数据。环境代码和算法代码分别位于 InstinctLab、instinct_rl，两个仓库均使用 `amp-omniretarget` 分支。沿用已有 Isaac Sim 5.1 / Isaac Lab / CUDA Python 环境并 editable 安装。

## 外部模型和数据

```bash
export OMNI_KIT_ACCEPT_EULA=YES
export INSTINCT_CONTACT9_DATASET=/absolute/path/2026-12-01_11-15-24_model30000_contact9
export INSTINCT_CONTACT9_CAPTURE_SNAPSHOT=/absolute/path/2026-12-01_11-15-24_model30000_contact9_env_snapshot_v2
```

保留完整已验证数据包和 snapshot。数据含 `reference.npz`、`initial_state.npz`、`physics_200hz.npz`、`contact_wrench_50hz.npz`、`contact_wrench_200hz.npz`、`terrain_mesh.npz` 和配套 JSON。Snapshot 需要完整 portable USD/mesh 引用树、`assets/asset_snapshot_report.json`、`assets/urdf/portable_prepared.urdf`、`assets/source_config/env.yaml` 以及 `physics/{joint,body,collision}_physics.json`。运行时恢复采集的驱动和物理参数。

显式设置以上变量支持独立源码 checkout；原工作区默认布局为 ROOT/work/InstinctLab、ROOT/work/instinct_rl 和 ROOT/datasets。现有诊断脚本的源码审计路径沿用这个工作区布局。

## 训练

```bash
python scripts/instinct_rl/train.py \
  --task Instinct-Parkour-Contact9-Amp-G1-v0 \
  --num_envs 1024 --seed 42 --headless --device cuda:0 \
  --max_iterations 30000 agent.save_interval=1000
```

动作状态对照组使用 `Instinct-Parkour-Contact9-MotionOnly-G1-v0`，其余设置相同。固定配套箱体、关闭地形课程、固定材料 mu=1/e=0，25 秒回合；当前完成奖励为一次 100 分。任务终止和允许接触按攀箱动作设置。

判别器窗口含 10 个已完成控制区间：motion-only 670 维，motion+wrench 2830 维。每个区间保留 4 个 5 ms 原生子步、9 个部位的外部 6D wrench。力矩以同一时刻 link origin 为参考；使用 heading 坐标和 F/(mg)、M/(mg*0.1m)。重置后的前 9 个历史不足窗口不参与 D 更新或 AMP 奖励；终止窗口在重置前封存。当前实现支持单 GPU 前馈 AMP。

## 混合初始化与接触终止

两种训练任务默认 `contact9_first_frame_probability=0.3`：每次重置以 30% 概率使用原首帧初始化（保留位置、朝向和关节小扰动，速度为零），以 70% 概率使用随机参考状态初始化（RSI）。RSI 在接近、攀爬、箱顶和下箱四段中等概率选段，再在该段有效帧内均匀抽样。独立随机数生成器不改变专家 AMP 窗口采样流。

RSI 按关节名称恢复实测关节位置/速度和根部世界姿态/速度，不插值、不扰动接触姿态、不截断关节位置。排除非有限、越限、违反姿态/高度/场地边界的帧和成功终点前不足 `contact9_rsi_min_remaining_s=1.0` 秒的尾部。同步恢复任务阶段和首次命令，清空支撑计时、进度、里程碑、动作目标缓存与 AMP 历史；不灌入专家接触力。出生在箱顶不会获得登顶奖励或计作本回合新登顶。

`first_frame/success_rate` 只统计从首帧开始的完整回合；`rsi_approach`、`rsi_climb`、`rsi_top`、`rsi_descent` 分别记录该起点组的后续完成率及完成回合数。这些条件率使用各自分母，计数从当前进程启动累计。正式评估和推理录像强制 100% 首帧初始化，以便比较完整任务表现。

接触终止仅保留头部接触地形（法向合力严格大于 1 N，三个物理步历史）；骨盆、躯干接触不再独立触发终止，其接触奖励与其它终止规则保持原配置。该模型头部碰撞体属于 torso_link，检测器按烘焙碰撞几何归属接触点，边界重合时保守判为头部；它不是原生 collider ID 判定。

本次采集数据验证：状态采样 7 组和重置逻辑 21 项 CPU 检查通过；两种任务各在 1024 环境检查全部 767 个关节范围内的候选起点（103 个越限帧被排除），首控制步无终止、状态精确恢复、历史和异步重置隔离通过。两路从 model_13000 完整恢复并各执行 3 轮真实优化，策略和判别器各增加 60 次 Adam 更新且全部有限；无效历史 AMP 奖励为零。该验证确认初始化与续训机制，不代表完整任务已收敛。

## 恢复与评估

恢复时可用 `--resume --load_run /absolute/run --checkpoint model_13000.pt --max_iterations 30000 --total_iterations 30000`，并保留任务、环境数、种子和保存间隔。额外的 `--total_iterations` 表示最终总预算；代码核验模型、D 和双优化器，恢复自适应学习率并依据实际 Adam 计数确定下一次更新。未保存的模拟器、回合、历史和 RNG 状态会重新初始化。

- `scripts/instinct_rl/validate_contact9_runtime.py`：实际 PPO/AMP 与时序运行核验。
- `scripts/instinct_rl/validate_contact9_physics.py`：支撑、失重、摩擦和手部接触核验。
- `scripts/instinct_rl/validate_contact9_success.py`：成功终止与 reset 边界核验。
- `scripts/instinct_rl/evaluate_contact9.py`：实际策略评估，固定每环境回合配额，可保留训练噪声。
- `scripts/instinct_rl/record_contact9_inference.py`：实际闭环策略录像和接触点法向力箭头，另存完整实测 wrench。

判别器使用力/力矩输入并不等于成功学会任务；应同时检查完整上下箱成功率、跌倒、滑移、载荷和成对消融。单条固定箱体动作不证明任意地形泛化。
