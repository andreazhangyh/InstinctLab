# 平地 Sonic AMP（amp-sonic）

使用指定的 pelvis-root OmniRetarget G1 模型和一条 Sonic 行走动作，训练全平地 AMP。地形课程关闭，自碰撞启用，仅过滤已确认互穿的两组膝盖与脚部碰撞对。脚底高度偏移为 0.0354 m。

环境代码和算法代码分别位于 InstinctLab、instinct_rl；两个仓库均使用 `amp-sonic` 分支，沿用已有 Isaac Sim 5.1 / Isaac Lab / CUDA Python 环境并 editable 安装。

## 外部模型和数据

保留 USD 的完整引用依赖，以及相邻同名 URDF。使用原始 Sonic 动作经脚本转换后的目录；模型、数据、权重和训练日志独立保存。

```bash
export OMNI_KIT_ACCEPT_EULA=YES
export INSTINCT_G1_OMNIRETARGET_USD=/absolute/path/g1_omniretarget.usd
export INSTINCT_SONIC_DATA_ROOT=/absolute/path/sonic_walk
```

数据目录需要 `sonic_walk_retargeted.npz`、`single_motion.yaml` 和转换审计 `manifest.json`。已有工作区数据为 `work/data/sonic_walk`。转换脚本为 `scripts/sonic_to_instinct.py`，源动作为 `sonic/210531/walk_forward_confident_002__A001.npz`，默认截取 [4,10) 秒。可使用 `scripts/verify_sonic_conversion.py --manifest /absolute/path/sonic_walk/manifest.json` 核验。

## 训练

在 InstinctLab 仓库目录运行，明确选择全平地任务：

```bash
python scripts/instinct_rl/train.py \
  --task Instinct-Parkour-Target-Amp-G1-Omni-Flat-v0 \
  --num_envs 1024 --seed 42 --headless --device cuda:0 \
  --max_iterations 30000 agent.save_interval=1000
```

算法分支修复 logit 正则系数映射，实际使用配置中的 0.04；AMP 奖励系数 0.25 由 PPO 入口应用一次。

`record_omni_inference.py` 和 `validate_omni_runtime.py` 的历史默认任务是粗糙地形，播放或验证平地时应显式指定上述 Flat 任务。录像还应设置 `--terrain-rows 1 --terrain-cols 2` 和实际的 run/checkpoint/output 路径。
