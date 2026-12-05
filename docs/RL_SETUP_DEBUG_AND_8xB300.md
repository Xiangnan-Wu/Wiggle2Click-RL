# Wiggle-to-Click (`v9.8.5b`) × PEAR 强化学习环境配置、联调排错与 8×B300 高速训练指南

本文档完整总结本仓库接入 `mit-han-lab/pear` 异步分布式 GRPO 引擎（同时支持 **Phase A 冻结 Grounder** 与 **Phase B.1 单权重 Planner + Grounder 联合 GRPO**）的**环境搭建、分阶段 Debug 验收流程、常见踩坑修复**，以及面向 **单机 8×B300（8 × 288 GB HBM3e）** 的高速资源分配方案与一键启动方式。

---

## 0. 整体架构与双环境分工

本系统由**两个相互隔离的 Python 虚拟环境**协作完成，避免 PyTorch / CUDA / MuJoCo 依赖冲突：

| 环境 | 默认路径示例 | 核心依赖 | 职责 |
|---|---|---|---|
| **PEAR `verl` 训练/推理环境** | `$WORK_DIR/envs/verl` | PyTorch (`cu130`), vLLM, Ray, FlashAttention-4/3/2, Liger, Transformers, TransferQueue | 运行 Ray Head、vLLM Rollout 引擎、FSDP2 Actor 训练、`AgentLoopWorkerTQ` 与 `JointGrounderProxy` |
| **LIBERO + SAM 2.1 仿真环境** | `$LIBERO_PYTHON`（如 `/data/code/LIBERO/.venv/bin/python`） | PyTorch (`cu128`), MuJoCo (`>=3.3`), Robosuite (`1.4`), LIBERO, SAM 2.1 Hiera-Large, OpenAI SDK | 作为 `WiggleLiberoEnv` 持久化子进程（`REUSE_PROCESS=True`）常驻 GPU，执行 512×512/256×256 硬件 EGL 渲染、主动雅可比微探测与 Action-Guided SAM 2.1 手部追踪 |

### 两种 RL 训练模式
- **Phase B.1（默认推荐，`WIGGLE_JOINT_GROUNDER=1`）**：单权重 **Planner + Grounder 联合 GRPO**。每个 `AgentLoopWorkerTQ` 内置本地异步 HTTP 代理 `JointGrounderProxy`，把单图非思考 Grounder 调用直接路由到正在训练的 vLLM 引擎（`T=1.0, top_p=1.0, top_k=-1, topk_log_probs=32`），无需单独起外部 Frozen Grounder，且 Planner 与 Grounder 在同一个 FSDP2 梯度步内联合优化。
- **Phase A（`WIGGLE_JOINT_GROUNDER=0`）**：只训练多视角思考 Planner，Grounder 指向外部冻结的 vLLM 服务（`WIGGLE_GROUNDER_URL`，默认 `T=0.0`）。

---

## 1. 环境配置与安装步骤（从零到就绪）

### 1.1 系统前提检查
在 GPU 节点上先确认以下四项基础条件：

```bash
# 1. GPU 与驱动可见（无需校验具体型号）
nvidia-smi -L

# 2. EGL 硬件渲染库存在（MuJoCo 硬件渲染必需）
ls /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# 3. 磁盘空间充足：每份 Qwen3.5-9B FSDP2 checkpoint 约 110 GB
#    建议 WORK_DIR 所在分区至少保留 350 GB 可用空间（max_actor_ckpt_to_keep=2 时安全）
df -h /data

# 4. CPU 核数（8xB300 运行 64 个并行 LIBERO 环境建议 >= 96 核）
nproc
```

### 1.2 准备权重与 LIBERO 数据集
需要提前准备好以下目录（可复用机器上已有的权重与 LIBERO，无需重复下载）：
1. **基座权重 `MODEL`**：`Qwen/Qwen3.5-9B`（HuggingFace 目录）。
2. **SAM 2.1 权重 `SAM2_CHECKPOINT`**：`sam2.1_hiera_large.pt`（约 898 MB）。
3. **LIBERO 源码与配置 `LIBERO_CONFIG_PATH`**：确认 `~/.libero/config.yaml` 中 `bddl_files`、`init_states`、`assets` 路径全部存在且可读。

### 1.3 安装 LIBERO + SAM 2.1 仿真环境（独立 venv）
如果机器上还没有现成的 LIBERO + SAM 2.1 环境，按以下最小清单构建：

```bash
# 示例：用 uv 或 conda 创建独立 Python 3.10/3.11 环境
uv venv /data/envs/libero --python 3.10
LIBERO_PY=/data/envs/libero/bin/python

# 安装 PyTorch + 仿真与视觉依赖
uv pip install --python "$LIBERO_PY" \
  torch torchvision \
  mujoco==3.3.2 robosuite==1.4.0 \
  numpy pillow opencv-python-headless scipy pyyaml openai hydra-core iopath timm einops

# 可编辑安装 LIBERO 与 SAM 2.1
uv pip install --python "$LIBERO_PY" --no-deps -e /path/to/LIBERO
uv pip install --python "$LIBERO_PY" --no-deps -e /path/to/segment-anything-2
```

> [!NOTE]
> 如果使用 PyTorch `>= 2.6`，加载 LIBERO 历史 `.init` 状态文件必须设置 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`（`run_8xb300.sh` 已自动注入）。

### 1.4 安装上游 PEAR 与 `verl` 训练环境
```bash
export PEAR_ROOT=/data/code/pear
export WORK_DIR=/data/pear_work

# 1. 克隆上游 mit-han-lab/pear（若尚未克隆）
git clone https://github.com/mit-han-lab/pear.git "$PEAR_ROOT"
cd "$PEAR_ROOT"

# 2. 构建 PEAR 的 verl 训练/vLLM 虚拟环境（耗时约 15~25 分钟）
#    - 在 Blackwell（B200/B300/GB300）上自动安装 flash-attn-4
#    - 在 Hopper（H100/H200）上自动编译 flash-attn-3
#    - 自动运行 test_training_environment_on_cpu.py 校验环境
WORK_DIR="$WORK_DIR" bash scripts/install.sh verl

# 可选：仅当需要对比 PEAR 官方 3D-Pose CPU 渲染基线时才需要安装 mesa
# WORK_DIR="$WORK_DIR" bash scripts/install.sh mesa
```

> [!TIP]
> **CUDA 13 Forward-Compat 兜底**：如果宿主机 NVIDIA 驱动低于 CUDA 13.0，但 `verl` 虚拟环境使用 `torch+cu130`，将 `cuda-compat-13-0` 放到 `$WORK_DIR/cuda-compat-13-0/usr/local/cuda-13.0/compat` 即可。本仓库的 `WiggleLiberoEnv.setup_env()` 会**自动把 `cuda-compat` 从 LIBERO 子进程的 `LD_LIBRARY_PATH` 中剥离**，保证 `verl`（CUDA 13）与 `LIBERO/EGL`（宿主机驱动）互不冲突。

### 1.5 安装本仓库 Bridge Patch 与软链接（一步完成）
回到本仓库根目录执行安装脚本（幂等，可重复运行）：

```bash
cd /path/to/RL
bash scripts/install_pear_bridge.sh "$PEAR_ROOT" "$WORK_DIR" "$LIBERO_PY"
```

该脚本自动完成三件事：
1. 将 [`pear_bridge/patches/pear_stateful_hooks.patch`](../pear_bridge/patches/pear_stateful_hooks.patch) 应用到 `$PEAR_ROOT`（涵盖全部 8 个文件：`agent_loop.py`、`grounder_proxy.py`、`tool_parser.py`、`tool.py`、`sim/env.py`、`sim/server.py`、`replay_buffer.py`、`trainer.py`），一次性启用：
   - `StatefulEnv.REUSE_PROCESS=True` 热复用（每个 worker 仅加载一次 SAM 2.1，跨 episode 只重置 MuJoCo 场景）
   - `v9.8.5b` 原版多视角 Prompt / 观测格式与容错 JSON 解析器
   - 每回合 `WIGGLE_MAX_TURN_TOKENS=8192` token 上限保护
   - 在线自适应难度采样（Beta 曲线聚焦可学习任务 + 防遗忘下界 `floor` + 无偏 30 题宏胜率指标）
   - **Phase B.1 单权重 Planner + Grounder 联合 GRPO**（`JointGrounderProxy` + 多轨迹 DAPO 去重 + Grounder 优势加权 + 单步联合 FSDP2 更新）
2. 建立软链接：
   - `$PEAR_ROOT/pear/envs/wiggle_libero` → 本仓库 `pear_bridge/wiggle_libero`
   - `$PEAR_ROOT/examples/models/qwen3_5_9b_wiggle` → 本仓库 `pear_bridge/recipes`
3. 以 `--no-deps -e` 可编辑安装 `wiggle2click` 到 `verl` 与 `LIBERO` 两个环境中（不破坏现有依赖版本）。

---

## 2. 分阶段 Debug 与冒烟测试清单（直到 RL 跑通）

**强烈建议严格按 Stage 0 → Stage 4 逐层排错**；每层只需 10 秒~3 分钟，比直接起全量 RL 盲猜日志快 10 倍。

### Stage 0：本地/纯 CPU 协议与脚本单元测试（~3 秒）
```bash
cd /path/to/RL
"$LIBERO_PY" -m pytest -q tests/
```
**通过标准**：全部测试通过（包含 5 原语动作校验、`_grounder_*` 内部字段剥离、`bash -n` 全部启动脚本语法检查）。

### Stage 1：单进程 LIBERO + 硬件 EGL + SAM 2.1 实机冒烟（~45 秒）
验证单张 GPU 上 `MuJoCo EGL` 渲染、主动雅可比微探测与真实 `SAM 2.1 Hiera-Large` 追踪完全正常：

```bash
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
PYTHONPATH="$PEAR_ROOT:$PEAR_ROOT/3rdparty/verl/src:/path/to/RL" \
"$LIBERO_PY" scripts/smoke_wiggle_pear_env.py \
  --suite libero_goal --task-id 0 --trial-id 0 \
  --tracker sam2 \
  --sam2-ckpt /path/to/sam2.1_hiera_large.pt \
  --gpu 4 \
  --grounding-mode direct_coords \
  --out-dir outputs/smoke_stage1
```
**通过标准**：
- 打印 `[open] ... image sizes=[(512, 512), (512, 512), (256, 256)]` 且 4 条 scripted action 全部执行成功；
- 打开 `outputs/smoke_stage1/open_view1.png` / `open_view2.png` / `open_wrist.png` 确认画面**正立（非倒置）、非全黑、能清晰看到桌面物体与夹爪光标叠加**。

### Stage 2：PEAR Hydra 配置与 Phase B.1 双角色链路 CPU 端到端单测（~15 秒，0 显存）
验证所有补丁模块无 `ImportError`、Hydra 参数合法、`JointGrounderProxy` 并发双视角请求 + `Qwen3.5` `<|image_pad|>` 对齐 + `score_centering` 32-head top-k 对齐 + 多轨迹优势广播缩放全部无误：

```bash
CUDA_VISIBLE_DEVICES="" \
PYTHONPATH="$PEAR_ROOT/pear/utils/sitecustomize:$PEAR_ROOT:$PEAR_ROOT/3rdparty/verl/src:/path/to/RL" \
"$WORK_DIR/envs/verl/bin/python" - << 'PYEOF'
from hydra import compose, initialize_config_dir
import pear.trainer.main, pear.trainer.trainer, pear.trainer.replay_buffer
import pear.agent_loop.agent_loop, pear.agent_loop.grounder_proxy, pear.envs.tool, pear.envs.wiggle_libero.env

with initialize_config_dir(version_base=None, config_dir="/data/code/pear/pear/configs"):
    cfg = compose(
        config_name="training",
        overrides=[
            "+qwen3_5=config",
            "data.train_batch_size=32",
            "actor_rollout_ref.actor.ppo_mini_batch_size=32",
            "actor_rollout_ref.actor.optim.lr=7e-7",
            "actor_rollout_ref.actor.checkpoint.load_contents=[model]",
            "actor_rollout_ref.actor.fsdp_config.fsdp_size=4",
            "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=4",
            "+actor_rollout_ref.model.override_config.attn_implementation=flash_attention_4",
        ],
    )
print("Hydra OK | lr=", cfg.actor_rollout_ref.actor.optim.lr,
      "temp=", cfg.actor_rollout_ref.rollout.temperature,
      "topk=", cfg.actor_rollout_ref.rollout.topk_log_probs,
      "score_centering=", cfg.actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering)
PYEOF
```
（将上面脚本中的 `/data/code/pear` 换成实际的 `$PEAR_ROOT`。）

### Stage 3：验证 Ray 集群资源槽位（~15 秒）
```bash
RAY_DETACH=1 PEAR_ROOT="$PEAR_ROOT" WORK_DIR="$WORK_DIR" MODEL="$MODEL" \
  bash pear_bridge/recipes/start_ray_8xb300.sh

RAY_TMPDIR="/var/tmp/${USER}/pear_wiggle_b300/ray" "$WORK_DIR/envs/verl/bin/ray" status
```
**通过标准**：`ray status` 中出现 `8.0 GPU`、`4.0 trainer`、`4.0 rollout`、`64.0 wiggle_libero`（若用 Phase A 的 `START_GROUNDER=1`，同时 `curl -sf http://127.0.0.1:18100/health` 返回 200）。

### Stage 4：小批量 2-Step 实机冒烟 RL（~10~15 分钟）
先跑一个 `STEPS=2 BATCH=8` 的轻量冒烟 run，确认完整 Rollout → TransferQueue → Joint FSDP2 Update → Weight Sync 闭环跑通：

```bash
PEAR_ROOT="$PEAR_ROOT" \
WORK_DIR="$WORK_DIR" \
MODEL="$MODEL" \
LIBERO_PYTHON="$LIBERO_PY" \
SAM2_CHECKPOINT=/path/to/sam2.1_hiera_large.pt \
RUN="$WORK_DIR/runs/wiggle_b300_smoke" \
EPISODES="$PEAR_ROOT/pear/envs/wiggle_libero/configs/libero_gso_smoke.json" \
BATCH=8 STEPS=2 SAVE_FREQ=2 WIGGLE_SESSION_CAP=16 \
  bash pear_bridge/recipes/run_8xb300.sh
```

**冒烟验收必须同时看到以下 8 条日志信号**：
1. `Phase B.1 Joint Planner+Grounder GRPO enabled (grounder_adv_scale=1.50)`
2. `JointGrounderProxy listening at http://127.0.0.1:<port>/v1 (T=1.00 top_p=1.0 topk=32 max_subtrajs=12)`
3. 首条 `EPISODE_END` 中出现 `'grounder_subtrajs': K`（`K > 0`），且 `sim/actions_*.jsonl` 中不含 `_grounder_*` 字段
4. `Phase B.1 joint step batch: planner=64 trajs (...) + grounder=... subtrajs (...)`
5. `actor/sc_sampler_head_mass` 与 `actor/sc_train_head_mass` 对齐到 `>= 0.999`（误差 `< 1e-4`，证明双角色 Top-K Score Centering 严丝合缝）
6. `actor/ppo_kl < 1e-3`、`actor/grad_norm < 1.0`、`actor/rollout_corr/rollout_ppl` 在 `1.4~1.7` 区间
7. `failure: 0`、无 `Traceback` / `EpisodeLost` / `OOM`
8. Step 2 正常写入 `$RUN/ckpt/global_step_2/actor/`

---

## 3. 常见报错与排错速查表

| 症状 / 报错 | 根因 | 解决方案 |
|---|---|---|
| `WeightsUnpickler error` / LIBERO 加载 `.init` 报错 | PyTorch 2.6+ 默认 `weights_only=True` | 确保设置 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`（`run_8xb300.sh` 已内置） |
| MuJoCo 报 `gladLoadGL` / `EGL failed` 或黑屏 | 1) `cuda-compat-13-0` 污染 LIBERO 的 `LD_LIBRARY_PATH`；2) `MUJOCO_EGL_DEVICE_ID` 与物理卡不匹配 | 确认 `env.py` 自动剥离了 `cuda-compat`；检查 `MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`、`MUJOCO_EGL_DEVICE_ID` 指向有效物理 GPU |
| Grounder HTTP 请求卡死或报 502 / Proxy Error | 系统环境变量 `http_proxy` 拦截了 `127.0.0.1` | 确保设置 `NO_PROXY=127.0.0.1,localhost`（脚本与 `env.py` 均已自动强制写入） |
| 9B 模型启动 vLLM 报 `RolloutKernels` TP 不匹配 | PEAR 内置 `Qwen3_5RolloutKernels` 仅支持 27B TP2/TP4 | **必须保留** `actor_rollout_ref.rollout.kernels=null`（`qwen3_5_9b.sh` 已自动配置） |
| 多进程 SAM 2.1 + EGL 偶发 CUDA Graph 崩溃或显存毛刺 | 多进程共享 GPU 时 Inductor CUDA Graph 与 EGL 上下文抢占 | 保持 `WIGGLE_SAM2_CUDAGRAPH_ENC=0`（其余 9 项优化仍贡献 `2.06×` 加速且 0 崩溃） |
| 联合更新/存盘时 Grounder 报 ReadTimeout | Hybrid Engine 暂停 vLLM 做 FSDP2 更新 + 保存 ckpt | `env.py` 在 `WIGGLE_JOINT_GROUNDER=1` 下已将 HTTP/Step 超时设为 `1200s / 1260s` |
| 大容量共享盘上 Ray 拒绝调度或频繁驱逐 | 磁盘占用率 > 95%（即使还剩几百 GB）触发 Ray 默认阈值 | 设置 `RAY_local_fs_capacity_threshold=0.99`（脚本已内置） |
| 某台机器缺少 `flash-attn-4` 或 TRT-LLM attention | 在非 Blackwell 机器上临时验证 `run_8xb300.sh` | 脚本不校验显卡型号，直接通过环境变量覆盖：`ATTN_IMPL='{text_config: flash_attention_3, vision_config: flash_attention_2}' USE_TRTLLM_ATTN=0` |
| 训练中后期 `parse` 失败率飙升、高胜率题遗忘 | `BATCH` 过小而 `lr` 过大、且无 KL 约束 | 遵循 PEAR 大 Batch 原则：8×B300 用 `BATCH=32, ACTOR_LR=7e-7`（或 `5e-7`）、`WIGGLE_ADAPTIVE_FLOOR=0.15`；切换超参热启动时加 `RESET_OPTIMIZER=1` |
| `WIGGLE_MAX_TURN_TOKENS` 被调小导致动作截断 | Thinking 模式单步 CoT + JSON 需要充足输出空间 | **严禁低于 `8192`**，同时保持 `MAX_RESPONSE=40960` |

---

## 4. 8×B300（单机 8×288 GB HBM3e）高速资源分配与启动指南

### 4.1 为什么这样分配？（实测瓶颈驱动的设计）

在 Wiggle-to-Click × LIBERO 异步 GRPO 中，实测耗时占比为 **Rollout 采样 + SAM 2.1/EGL 仿真占 ~80%，FSDP2 训练更新占 ~20%**。
单机 **8×B300 拥有 `8 × 288 GB = 2,304 GB` HBM3e 显存**（单卡是 H100 80GB 的 `3.6×`），因此最佳高速拓扑是 **「4 卡 Trainer/Hybrid + 4 卡常驻 Rollout/仿真」**：

```mermaid
flowchart LR
  subgraph G03["GPUs 0-3 (4 x 288 GB HBM3e): Trainer + Hybrid Rollout"]
    direction TB
    T_R["Rollout 期 (~85% 时间): 4x TP=1 vLLM (0.72 util = 207 GB/卡)<br/>服务 Planner + Grounder"]
    T_U["Update 期 (~15% 时间): vLLM Sleep -> FSDP2 Trainer<br/>FSDP=4, Ulysses SP=4, FA4, TOK_PER_GPU=69632, Adam 常驻 HBM"]
    T_R <-->|"sleep/wake (~1.5s) + NVLink5 权重同步"| T_U
  end

  subgraph G47["GPUs 4-7 (4 x 288 GB HBM3e): 常驻 Standalone Rollout + 仿真池"]
    direction TB
    R_S["4x 常驻 TP=1 vLLM (0.62 util = 178 GB/卡)<br/>Trainer 更新期间永不停摆"]
    S_W["64x 热 SAM 2.1 Hiera-Large + 硬件 MuJoCo EGL<br/>WIGGLE_SAM2_GPUS=4,5,6,7 -> 每卡 16 进程 (~56 GB/卡)"]
  end

  S_W -->|"AgentLoopWorkerTQ + JointGrounderProxy"| R_S
  S_W -->|"并发负载均分至全部 8 路 vLLM"| T_R
  T_U -->|"FSDP2 联合梯度更新 (1 步/batch)"| R_S
```

### 4.2 单卡显存与吞吐精确核算

| 卡号 | 角色分配 | 显存明细（单卡 288 GB HBM3e） | 关键设计原因 |
|---|---|---|---|
| **GPUs 0, 1, 2, 3**（4 卡） | **FSDP2 Trainer** + **Hybrid Rollout vLLM**（`HYBRID_ENGINE=1`） | • Rollout 期：`207 GB` vLLM (`0.72`) + `18 GB` 常驻 HBM Adam = **`225 / 288 GB`**（余 `63 GB`）<br>• Update 期：`9 GB` FSDP 权重 + `18 GB` Adam + `~80 GB` 激活（`TOK_PER_GPU=69632`, `FA4`）= **`~110 / 288 GB`** | 1. **彻底取消 CPU Optimizer Offload**（`optimizer_offload=False`）和 Activation Offload，全链路 HBM3e 8 TB/s 跑满；<br>2. `FSDP=4, Ulysses SP=4` 使 `dp_size=1`，彻底消除 40K 长 Planner 与 350-token 短 Grounder 之间的 DP 负载不均（`minmax_diff=0`）；<br>3. 不放任何 SAM2/EGL 进程，Trainer NCCL 零干扰。 |
| **GPUs 4, 5, 6, 7**（4 卡） | **4× 常驻 Standalone vLLM** + **64× 热 SAM 2.1 & 硬件 EGL** | • `178 GB` vLLM (`0.62`) + `56 GB`（16 个 SAM 2.1 + EGL worker，实测 `~3.5 GB/worker`）= **`234 / 288 GB`**（余 `54 GB`） | 1. 4 路常驻 vLLM + 4 路 Hybrid vLLM = **8 路 TP=1 vLLM 全开**；<br>2. 64 路热仿真同时跑 **8 组 `rollout.n=8`**（为 4×H100 的 `4×` 并发）；<br>3. `WIGGLE_SAM2_GPUS=4,5,6,7` 原子轮询严格均分 `16/16/16/16`。 |

### 4.3 4×H100（实测）vs 8×B300（预期）性能对比

| 维度 | 4×H100 (80 GB) 实测配置 | 8×B300 (288 GB) 默认配置 |
|---|---|---|
| Rollout vLLM 引擎数 | 3 路（2 Hybrid + 1 Standalone） | **8 路**（4 Hybrid + 4 Standalone） |
| 并发热 SAM 2.1 + EGL 环境数 | 16（2 组 × 8） | **64**（8 组 × 8，4× 并发） |
| Trainer 架构 | `FSDP=2, SP=2`, FA3, `TOK_PER_GPU=22528`, CPU Optimizer Offload | **`FSDP=4, SP=4`, FA4, `TOK_PER_GPU=69632`, HBM 原生 Adam** |
| Batch Size / LR | `BATCH=16`（128 Planner + ~1,320 Grounder）, `lr=5e-7` | **`BATCH=32`**（256 Planner + ~2,640 Grounder）, **`lr=7e-7`** |
| 单步总耗时 | ~47 分钟（`BATCH=16`） | 预计 **~10–14 分钟**（`BATCH=32`，等效吞吐 **~8–10×**） |

### 4.4 一键启动命令（不校验显卡型号）

脚本位置：
- [`pear_bridge/recipes/start_ray_8xb300.sh`](../pear_bridge/recipes/start_ray_8xb300.sh)（8 卡 Ray Head 启动器，支持前台或 `RAY_DETACH=1` 后台启动）
- [`pear_bridge/recipes/run_8xb300.sh`](../pear_bridge/recipes/run_8xb300.sh)（8×B300 一键高速启动器，默认 `AUTO_START_RAY=1` 自动拉起 Ray，**不做任何显卡型号校验**）

#### 场景 A：默认高速全量训练（Phase B.1 联合 Planner+Grounder GRPO + Hybrid 8 路 vLLM + 64 并发仿真）
```bash
PEAR_ROOT=/data/code/pear \
WORK_DIR=/data/pear_work \
MODEL=/data/checkpoints/Qwen3.5-9B \
LIBERO_PYTHON=/data/envs/libero/bin/python \
SAM2_CHECKPOINT=/data/weights/sam2.1_hiera_large.pt \
RUN=/data/pear_work/runs/wiggle_b300_b1_v1 \
  bash pear_bridge/recipes/run_8xb300.sh
```

> 建议放在 `tmux` 或 `nohup ... >/dev/null 2>&1 < /dev/null &` 中后台长期运行；主日志会实时写入 `$RUN/train.log`，结构化指标写入 `$RUN/metrics_*.jsonl`。

#### 场景 B：从已有 Checkpoint 热启动并重置 Adam 优化器（换大 Batch / 切 Phase B.1 推荐）
```bash
# 先创建只含 actor 的 handoff 软链接（零磁盘复制，步数从 Step 1 重新计数）
mkdir -p /data/pear_work/runs/wiggle_b300_b1_v2/handoff/global_step_0
ln -sfn /path/to/old_ckpt/global_step_65/actor \
        /data/pear_work/runs/wiggle_b300_b1_v2/handoff/global_step_0/actor

PEAR_ROOT=/data/code/pear \
WORK_DIR=/data/pear_work \
MODEL=/data/checkpoints/Qwen3.5-9B \
LIBERO_PYTHON=/data/envs/libero/bin/python \
SAM2_CHECKPOINT=/data/weights/sam2.1_hiera_large.pt \
RUN=/data/pear_work/runs/wiggle_b300_b1_v2 \
RESUME_FROM=/data/pear_work/runs/wiggle_b300_b1_v2/handoff/global_step_0 \
RESET_OPTIMIZER=1 \
  bash pear_bridge/recipes/run_8xb300.sh
```

#### 场景 C：常用一键切换环境变量

| 需求 | 追加的环境变量 |
|---|---|
| 关闭 Hybrid，改用纯 4+4 Separate-Async（不休眠 vLLM） | `HYBRID_ENGINE=0` |
| 切回 Phase A（冻结外部 Grounder `T=0.0`，自动在 GPU 7 起 0.18-util Grounder） | `WIGGLE_JOINT_GROUNDER=0 WIGGLE_GROUNDER_TEMPERATURE=0.0 START_GROUNDER=1` |
| 加大 Grounder 梯度权重（从 `~5.8%` 提到 `~14%`） | `WIGGLE_GROUNDER_ADV_SCALE=3.5` |
| 更大 Batch / 更高并发（例如 192+ 核 B300 节点冲 `BATCH=64`） | `BATCH=64 ACTOR_LR=1e-6 WIGGLE_SESSION_CAP=96` |
| 启用 Stage 2 四套件全量（含 `libero_10` 40 任务） | `EPISODES=$PEAR_ROOT/pear/envs/wiggle_libero/configs/libero_4suite_all.json` |
| 重启已有旧 Ray 集群后再开跑 | `RESTART_RAY=1` |
| 在非 Blackwell 测试卡上复用此脚本跑通 | `ATTN_IMPL='{text_config: flash_attention_3, vision_config: flash_attention_2}' USE_TRTLLM_ATTN=0 OPTIMIZER_OFFLOAD=True` |

---

## 5. 训练监控与健康巡检常用命令

```bash
RUN=/data/pear_work/runs/wiggle_b300_b1_v1

# 1. 实时看联合 Batch 构成、无偏 30 题宏胜率与关键指标
grep -E "Phase B\.1 joint step batch|Adaptive sampler step summary|Saving checkpoint" "$RUN/train.log" | tail -n 20

# 2. 检查有无异常或解析失败暴涨
grep -E "Traceback|RuntimeError|ValueError|OOM|TRAJECTORY_RESTART" "$RUN/train.log" | tail -n 20

# 3. 实时看 8 卡显存与利用率 + 磁盘余量
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
df -h "$RUN"
```
