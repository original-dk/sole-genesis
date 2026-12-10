# SOLE on Genesis

本项目在当前目录复现 [SOLE Searching](https://arxiv.org/html/2612.01397v1) 的 Unitree G1 训练链路。仿真使用 Genesis 1.4.5，项目使用 uv 和 Python 3.11。世界模型沿用 `readable-mimic` 的世界坐标状态、局部坐标增量、在线归一化和多步预测设计。

## 阶段与依赖

| 阶段 | 入口 | 输入 | 产物及用途 |
| --- | --- | --- | --- |
| 1a 落脚仿真 | `collect-drops` | 地形、随机落脚速度与倾角、载荷、摩擦与横推 | `.npy` 记录保持、下坠、倾倒和滑移 |
| 1b 标签拟合 | `train-label` | 1a 的物理结果 | `label.pt`，生成阶段 2 的监督目标和阶段 3 的落脚训练信号 |
| 2a 感知预训练 | `train-encoder` | `label.pt`、独立传感器轨迹 | `encoder-1.pt`，单次扫描内固定传感器位姿 |
| 2b 感知微调 | `train-encoder --resume` | `encoder-1.pt` 和 `label.pt` | `encoder-2.pt`，学习带扫描内运动的 LiDAR 数据 |
| 3 策略训练 | `train-policy` | 冻结的 `encoder-2.pt` 和 `label.pt`、Genesis G1 轨迹 | `policy.pt`，包含 actor、critic、WM 和优化器 |

阶段 3 每轮先从 Genesis 收集真实转移，然后用 8 步窗口拟合 WM，最后在 WM 内展开 32 步（0.64 秒），用一阶梯度更新 actor，用 TD(λ) 更新 critic。这里的 WM 和策略同步迭代，进入阶段 3 时即可一起训练。策略读取编码器的预测地图，真实地形和标签模型用于训练时的动力学预测、奖励、低可供性触地终止和 critic。执行 `eval-policy` 时加载编码器和 actor。

## Ubuntu 安装

训练环境使用 Ubuntu、NVIDIA GPU 和支持 CUDA 12.8 的 NVIDIA 驱动。用 uv 安装 Python 3.11，项目通过 `uv.lock` 锁定 PyTorch 2.9 的 CUDA 12.8 构建和 Genesis 1.4.5。[Genesis 安装说明](https://genesis-world.readthedocs.io/en/v1.4.5/user_guide/overview/installation.html) · [PyTorch 版本说明](https://pytorch.org/get-started/previous-versions/)

在 SOLE 项目根目录运行以下命令。[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)

```bash
sudo apt-get update
sudo apt-get install -y build-essential ca-certificates curl libgl1 libegl1 libglib2.0-0
nvidia-smi

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.11
uv sync --locked

uv run --locked python -c 'import genesis, torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); print(torch.ones(1, device="cuda"))'
uv run --locked sole --help
```

G1 的 MJCF 和配套网格随 SOLE 包安装，源码位于 [G1 资产目录](src/sole_genesis/assets/g1_description)。训练、评估和单元测试默认读取这份资产。`--robot` 可传入其他对应的 29 自由度 G1 MJCF。仿真加载时用平底足碰撞几何，与落脚实验共用规格。

安装后可运行单元测试和一小批 Genesis 落脚，确认环境能启动。

```bash
uv run --locked python -m unittest discover -s tests -v
uv run --locked sole collect-drops --device cuda --terrain flat --samples 8 --envs 4 --out runs/smoke/drops.npy
```

## 训练命令

下面是一组可连贯运行的命令。数据示例用间隙地形、三个难度，新地形种子用于评估。正式实验可增加地形种类、种子和样本量。

```bash
# 阶段 1a
uv run --locked sole collect-drops --device cuda --terrain gaps --levels 3,6,9 --terrain-seed 7 --samples 1000000 --envs 4096 --out runs/drops-train.npy
uv run --locked sole collect-drops --device cuda --terrain gaps --levels 3,6,9 --terrain-seed 7401 --samples 100000 --envs 4096 --out runs/drops-validation.npy

# 阶段 1b
uv run --locked sole train-label --device cuda --drops runs/drops-train.npy --epochs 30 --out runs/label.pt
uv run --locked sole eval-label --device cuda --label runs/label.pt --drops runs/drops-validation.npy

# 阶段 2a，固定单帧扫描位姿
uv run --locked sole train-encoder --device cuda --terrain train --levels 1,3,5,7,9,10 --label runs/label.pt --steps 16000 --out runs/encoder-1.pt

# 阶段 2b，加入扫描内运动
uv run --locked sole train-encoder --device cuda --terrain train --levels 1,3,5,7,9,10 --label runs/label.pt --resume runs/encoder-1.pt --steps 6000 --out runs/encoder-2.pt

# 阶段 3，冻结 encoder-2 并训练 G1
uv run --locked sole train-policy --device cuda --terrain gaps --levels 1,3,5,7,9,10 --label runs/label.pt --encoder runs/encoder-2.pt --envs 512 --iterations 26000 --out runs/policy.pt
```

论文使用 8 个训练地形种子、21 类地形、800 万次落脚和 100 万次独立验证落脚。可以按种子、地形或难度拆分 `collect-drops`，再通过 `--drops runs/drop-shards/*.npy` 一次传入多份数据，避免为落脚数据构建大型碰撞场景。阶段 3 支持逗号分隔的多地形组合，按通过进度在每类地形内调整难度。若需要分批训练地形，使用 `--resume runs/policy.pt` 加载优化器并继续指定的迭代数，Genesis 轨迹缓存会重新采集。论文的策略训练是 8192 个并行仿真环境、每轮平均 2.5 步、每轮 2 次策略更新。实际并行数可按本机显存用 `--envs` 调整。见[论文第 3 节与附录 K](https://arxiv.org/html/2612.01397v1)。

### 编码器训练进度

日志默认每 10 步输出损失和平均每步用时，耗时较长时会在训练循环内额外报告进度。`--log-every 1` 可逐步打印。权重在第 1 步、每 250 步和最后一步保存，可用 `--save-every` 调整保存间隔。因此两次保存之间，权重文件的修改时间会保持原值。

默认每步生成 32 条轨迹，每条包含 20 次扫描，每次扫描含 20,000 条 LiDAR 射线和 64×40 条深度射线。Ubuntu 上的 NVIDIA Ampere 及更新架构使用融合的 Triton 射线求交，首次运行会即时编译内核。支持原生 BF16 的 CUDA 设备默认使用混合精度训练编码器，地形与监督目标以 FP32 计算。启动日志会打印 `raycast` 和 `precision`，`--precision fp32` 可用于精度对照。

用正式训练的默认扫描与批量参数跑 5 步。第 1 步包含首次编译，测速时看后续日志的 `step_s`。

```bash
uv run --locked sole train-encoder --device cuda --terrain train --levels 1,3,5,7,9,10 \
  --label runs/label.pt --steps 5 --log-every 1 --out runs/encoder-speed.pt
```

以上短测试用于测速和检查显存。正式阶段 2a 使用上面的训练命令及 16,000 步配置，`--resume` 用于将正式训练的阶段 2a 权重传给阶段 2b。

## 评估命令

```bash
# 编码器评估与验证落脚文件使用相同的地形、难度顺序、分辨率和地形种子
uv run --locked sole eval-encoder --device cuda --terrain gaps --levels 3,6,9 --terrain-seed 7401 --encoder runs/encoder-2.pt --drops runs/drops-validation.npy

# 34 类，两个新地形种子，每个地形和难度单元每个种子 8 台机器人
uv run --locked sole eval-policy --device cuda --terrain all --levels 1,3,5,7,9,10 --terrain-seeds 7401,7402 --episodes-per-cell 8 --dr nominal --encoder runs/encoder-2.pt --policy runs/policy.pt --out runs/evaluation.json

# 困难组，匹配域随机化
uv run --locked sole eval-policy --device cuda --terrain hard --levels 9,10 --terrain-seeds 7401,7402 --episodes-per-cell 8 --dr matched --encoder runs/encoder-2.pt --policy runs/policy.pt --out runs/evaluation-hard-dr.json
```

标签评估输出 AUROC、BCE 和准确率，编码器评估增加机器人周围 1 m 的高度 MAE。两者默认使用论文的标称触地状态查询可供性，`--actual-touchdown` 可改为读取每次落脚的真实速度和倾角。策略评估以机器人沿命令方向前进 3.5 m 且未倒下为成功，并按地形、难度、种子输出结果和 All、Held-out、Hard 汇总。评估的分组与[论文附录 H](https://arxiv.org/html/2612.01397v1)对应。

## 与论文的实现差异

- 物理引擎采用 Genesis。训练地形和 34 类评测地形按论文附录参数自行生成，其中石块、托盘、混合地形和部分障碍采用简化的高度场几何。首次构建高分辨率 Genesis 地形需要预处理，正式配置默认使用 0.025 m 网格。
- 感知使用高度场射线求交，合成 LiDAR 扫描与 D435 深度。扫描轨迹、距离噪声、扫描内运动和立体相机误差使用近似模型。论文的随关节变化的机身遮挡与深度重复帧仍是实现差异。编码器评估以模拟扫描轨迹上的物理落脚为样本。
- 训练的落脚项、世界模型与查询结构保留了论文的主要机制。奖励系数、摩擦与接触实现、跌倒阈值边界处理和随机化根据 Genesis 与公开细节定值。`--heights-only` 关闭策略的可供性输入和训练标签信号，感知编码器仍与当前 checkpoint 一致。
- 论文规模的 GPU 训练、完整基线对比和真机部署仍待验证。

`common.py` 和 `rotations.py` 来自 `readable-mimic`，许可见 [LICENSE.readable-mimic](LICENSE.readable-mimic)。随包分发的 Unitree G1 网格适用 [BSD 3-Clause 许可](src/sole_genesis/assets/g1_description/LICENSE)。
