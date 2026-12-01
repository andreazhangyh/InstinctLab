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

## 恢复与评估

恢复时可用 `--resume --load_run /absolute/run --checkpoint model_1000.pt --max_iterations 30000 --total_iterations 30000`，并保留任务、环境数、种子和保存间隔。额外的 `--total_iterations` 表示最终总预算；代码核验模型、D 和双优化器，恢复自适应学习率并依据实际 Adam 计数确定下一次更新。未保存的模拟器、回合、历史和 RNG 状态会重新初始化。

- `scripts/instinct_rl/validate_contact9_runtime.py`：实际 PPO/AMP 与时序运行核验。
- `scripts/instinct_rl/validate_contact9_physics.py`：支撑、失重、摩擦和手部接触核验。
- `scripts/instinct_rl/validate_contact9_success.py`：成功终止与 reset 边界核验。
- `scripts/instinct_rl/evaluate_contact9.py`：实际策略评估，固定每环境回合配额，可保留训练噪声。
- `scripts/instinct_rl/record_contact9_inference.py`：实际闭环策略录像和接触点法向力箭头，另存完整实测 wrench。

判别器使用力/力矩输入并不等于成功学会任务；应同时检查完整上下箱成功率、跌倒、滑移、载荷和成对消融。单条固定箱体动作不证明任意地形泛化。
