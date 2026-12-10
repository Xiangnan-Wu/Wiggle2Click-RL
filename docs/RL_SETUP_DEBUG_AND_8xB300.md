# Wiggle-to-Click (`v9.8.5b`) × PEAR RL 部署、联调与 8×B300 高速启动手册（Agent 可直接执行版）

> **面向读者**：在目标 GPU 节点（默认单机 **8×B300，8 × 288 GB HBM3e**）上接手环境配置、排错联调并拉起 RL 训练的 **AI Agent**（同样适用于人类工程师）。
> **目标**：从零（或复用机器上已有权重/环境）出发，严格通过 **Stage 0 → Stage 4** 五道自动化验收门禁后，一键后台拉起高速 **Phase B.1（单权重 Planner + Grounder 联合 GRPO）** 训练并确认健康运行。

---

## 0. Agent 执行协议与红线约束（必读）

### 0.1 标准执行顺序（严格按序，前一关不通过不进下一关）
1. **探测复用**（§1.1）：先扫描宿主机是否已有 `Qwen3.5-9B`、`sam2.1_hiera_large.pt`、`LIBERO`、`pear`、`verl`，能复用绝不重复下载。
2. **补齐环境与打补丁**（§1.2–§1.5）：配齐 `LIBERO+SAM2` 与 `PEAR verl` 两套隔离环境，执行 `install_pear_bridge.sh`。
3. **五道门禁验收**（§2）：依次跑通 `STAGE0_OK` → `STAGE1_OK` → `STAGE2_OK` → `STAGE3_OK` → `STAGE4_OK`（2-Step 实机冒烟）。
4. **后台拉起全量 8×B300 训练**（§4.3）：默认直接启动 **Phase B.1 联合 GRPO**（`run_8xb300.sh`，不校验显卡型号），并用 §5 巡检脚本在启动后 5 分钟与 15 分钟复核零报错与首步梯度更新成功。

### 0.2 不可违反的硬红线（Non-Negotiable Invariants）
- **严禁调低 `WIGGLE_MAX_TURN_TOKENS`**：必须保持 `>= 8192`（默认 `8192`，`MAX_RESPONSE=40960`）；调小会截断 Thinking CoT + JSON 动作。
- **严禁使用特权仿真追踪器**：必须保持 `WIGGLE_TRACKER_TYPE=sam2`（纯 RGB 真实 SAM 2.1 Hiera-Large），保证 Train-Eval 零差距。
- **Qwen3.5-9B 必须禁用 PEAR 27B Rollout Kernel**：保持 `actor_rollout_ref.rollout.kernels=null`（`qwen3_5_9b.sh` 已配好，勿改）。
- **脚本不做显卡型号校验**：`run_8xb300.sh` 与 `start_ray_8xb300.sh` 故意不包含任何 `nvidia-smi` 型号断言，直接按 8×B300 高速参数启动。
- **严禁自杀式 `pkill -f`**：停止进程时必须用 `[p]attern` 括号技巧或精确 PID，禁止 `pkill -f "<当前命令行里出现的字符串>"`。
- **长期训练必须完全脱离终端**：使用 `nohup ... </dev/null >/dev/null 2>&1 &` 并记录 PID，避免 SSH 断开导致训练被 SIGHUP 杀掉。
- **磁盘防爆检查**：每份 Qwen3.5-9B FSDP2 checkpoint 约 **`110 GB`**。目标分区剩余空间 `>= 350 GB` 时保留 `MAX_ACTOR_CKPT_TO_KEEP=2`；若 `< 260 GB` 则必须设 `MAX_ACTOR_CKPT_TO_KEEP=1`；若 `< 150 GB` 先清理磁盘再开训。

---

## 1. 环境探测、配置与安装（Agent 可直接按块执行）

### 1.1 先探测宿主机已有资源并统一导出变量
先执行探测脚本，复用已有目录，确认磁盘、CPU、GPU 与 EGL 库：

```bash
# 1. 基础硬件与系统探测（注意：只看数量与余量，不限制显卡型号）
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "CPU_CORES=$(nproc)"
df -h . /data /tmp 2>/dev/null || df -h
ls -la /usr/share/glvnd/egl_vendor.d/ 2>/dev/null || echo "WARN: NVIDIA EGL json not in default path"

# 2. 快速搜索机器上是否已有权重或仓库（按需调整根目录）
find /data /workspace /mnt /home "$HOME" -maxdepth 4 \
  \( -name "Qwen3.5-9B" -o -name "sam2.1_hiera_large.pt" -o -name "LIBERO" -o -name "pear" \) \
  2>/dev/null | head -n 40
```

确定路径后，在当前 shell 统一导出以下 **7 个核心变量**（后续所有命令均直接引用它们，零硬编码）：

```bash
export WIGGLE2CLICK_ROOT="$(pwd -P)"                       # 本仓库根目录（含 pear_bridge/ 和 wiggle2click/）
export PEAR_ROOT="/data/code/pear"                         # mit-han-lab/pear 克隆目录
export WORK_DIR="/data/pear_work"                          # PEAR envs/verl、cache 与 runs 目录（需 >=350GB 空间）
export MODEL="/data/checkpoints/Qwen3.5-9B"                # Qwen3.5-9B HuggingFace 权重目录
export LIBERO_REPO="/data/code/LIBERO"                     # Lifelong-Robot-Learning/LIBERO 源码目录
export LIBERO_PYTHON="/data/envs/libero/bin/python"        # 独立 LIBERO + SAM 2.1 虚拟环境 Python
export SAM2_CHECKPOINT="/data/weights/sam2.1_hiera_large.pt" # SAM 2.1 Hiera-Large 权重文件
export LIBERO_CONFIG_PATH="${HOME}/.libero"                # 含 config.yaml 的目录
```

> **为什么需要两套独立 Python 环境？**
> - `$WORK_DIR/envs/verl`（PEAR 官方 `cu130` 环境）：跑 Ray、vLLM、FSDP2 训练、`AgentLoopWorkerTQ` 与 `JointGrounderProxy`。
> - `$LIBERO_PYTHON`（独立 `cu128/cu12x` 环境）：跑持久化 `WiggleLiberoEnv` 子进程（MuJoCo 硬件 EGL + SAM 2.1）。两套环境完全隔离，避免 PyTorch/CUDA/EGL/transformers 版本互相打架。

### 1.2 下载缺失的权重与 LIBERO 源码（若宿主机已有则跳过对应项）

```bash
# 1. Qwen3.5-9B（如 $MODEL 不存在）
if [ ! -f "$MODEL/config.json" ]; then
  mkdir -p "$MODEL"
  hf download Qwen/Qwen3.5-9B --local-dir "$MODEL" \
    || huggingface-cli download Qwen/Qwen3.5-9B --local-dir "$MODEL"
fi

# 2. SAM 2.1 Hiera-Large 权重（~898 MB，如不存在）
if [ ! -s "$SAM2_CHECKPOINT" ]; then
  mkdir -p "$(dirname "$SAM2_CHECKPOINT")"
  curl -fL "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt" \
    -o "$SAM2_CHECKPOINT"
fi

# 3. LIBERO 源码（注意：本系统只需要 repo 自带的 bddl_files / init_files / assets，
#    完全不需要下载 50 GB 的离线 HDF5 demonstrations！）
if [ ! -d "$LIBERO_REPO/libero/libero/bddl_files" ]; then
  git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_REPO"
fi

# 4. 生成标准 ~/.libero/config.yaml（5 个字段必须齐全且指向真实目录）
mkdir -p "$LIBERO_CONFIG_PATH"
cat > "$LIBERO_CONFIG_PATH/config.yaml" << EOF
assets: ${LIBERO_REPO}/libero/libero/assets
bddl_files: ${LIBERO_REPO}/libero/libero/bddl_files
benchmark_root: ${LIBERO_REPO}/libero/libero
datasets: ${LIBERO_REPO}/datasets
init_states: ${LIBERO_REPO}/libero/libero/init_files
EOF
```

### 1.3 构建 LIBERO + SAM 2.1 虚拟环境（若 `$LIBERO_PYTHON` 尚不存在）

```bash
if [ ! -x "$LIBERO_PYTHON" ]; then
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  VENV_DIR="$(dirname "$(dirname "$LIBERO_PYTHON")")"
  uv venv "$VENV_DIR" --python 3.10

  # 核心依赖（注意不要直接 pip install LIBERO 而不加 --no-deps，LIBERO 的旧 setup.py 会降级 torch！）
  uv pip install --python "$LIBERO_PYTHON" \
    torch torchvision \
    mujoco==3.3.2 robosuite==1.4.0 \
    numpy pillow opencv-python-headless scipy pyyaml \
    openai hydra-core omegaconf iopath timm einops antlr4-python3-runtime portalocker pytest

  # 可编辑安装 LIBERO（--no-deps 防止覆盖现代 torch/mujoco）
  uv pip install --python "$LIBERO_PYTHON" --no-build-isolation --no-deps -e "$LIBERO_REPO"

  # 安装 Meta SAM 2.1（SAM2_BUILD_CUDA=0 避免跨 CUDA 版本编译问题；运行时使用 cuDNN SDPA 全速推理）
  SAM2_REPO="$(dirname "$LIBERO_REPO")/sam2"
  [ -d "$SAM2_REPO" ] || git clone https://github.com/facebookresearch/sam2.git "$SAM2_REPO"
  SAM2_BUILD_CUDA=0 uv pip install --python "$LIBERO_PYTHON" --no-build-isolation --no-deps -e "$SAM2_REPO"
fi

# 快速验证关键模块可导入
"$LIBERO_PYTHON" -c "import torch, mujoco, robosuite, libero, sam2, openai; print('LIBERO_ENV_OK', torch.__version__, 'cuda_avail=', torch.cuda.is_available())"
```

### 1.4 克隆并安装上游 PEAR + `verl` 训练环境

```bash
# 1. 克隆上游 PEAR，并切到已验证 100% 兼容本补丁的基准提交 fc50488
if [ ! -d "$PEAR_ROOT/.git" ]; then
  git clone https://github.com/mit-han-lab/pear.git "$PEAR_ROOT"
  git -C "$PEAR_ROOT" checkout fc50488
fi

# 2. 构建 PEAR verl 环境（约 15~25 分钟；会自动签出并打补丁到 3rdparty/verl，
#    Blackwell 节点自动装 flash-attn-4，Hopper 节点自动编译 flash-attn-3）
if [ ! -x "$WORK_DIR/envs/verl/bin/python" ]; then
  (cd "$PEAR_ROOT" && WORK_DIR="$WORK_DIR" bash scripts/install.sh verl)
else
  # 若复用已有 verl 环境，确保 3rdparty/verl 已签出且补丁状态一致
  (cd "$PEAR_ROOT" && bash 3rdparty/verl/scripts/checkout_verl.sh)
fi

# 快速验证 verl 环境
"$WORK_DIR/envs/verl/bin/python" -c "import torch, vllm, ray, transformers, verl; print('VERL_ENV_OK', torch.__version__, 'vllm=', vllm.__version__, 'ray=', ray.__version__)"
```

> **可选 CUDA 13 Forward-Compat**：如果宿主机驱动较老（`< CUDA 13.0`）导致 `verl` 报驱动版本过低，把 `cuda-compat-13-0` 放到 `$WORK_DIR/cuda-compat-13-0/usr/local/cuda-13.0/compat`；脚本会自动给 `verl` 注入，且 `WiggleLiberoEnv.setup_env()` 会**自动从 LIBERO 子进程里剥离 `cuda-compat`**，避免破坏宿主机 EGL。

### 1.5 一键应用本仓库 Bridge 补丁与软链接（含 Phase A + 自适应采样 + Phase B.1）

```bash
cd "$WIGGLE2CLICK_ROOT"
bash scripts/install_pear_bridge.sh "$PEAR_ROOT" "$WORK_DIR" "$LIBERO_PYTHON"
```

> 如果 `git apply` 报冲突（例如宿主机 `$PEAR_ROOT` 不在 `fc50488` 提交上），先检查 `git -C "$PEAR_ROOT" status`，若是干净仓库则执行 `git -C "$PEAR_ROOT" checkout fc50488` 后重跑 `install_pear_bridge.sh`。

---

## 2. 五道自动化 Debug 验收门禁（Stage 0 → Stage 4）

Agent **必须严格按顺序执行**以下 5 个验收步骤，每步看到对应的 `STAGE*_OK` 标记后再进下一步。

### Stage 0：协议、单测与全部 Shell 脚本语法校验（~3 秒）
```bash
cd "$WIGGLE2CLICK_ROOT"
"$LIBERO_PYTHON" -m pytest -q tests/ && echo "STAGE0_OK"
```
**预期**：全部用例 PASS，打印 `STAGE0_OK`。

### Stage 1：单卡 LIBERO + 硬件 GPU EGL + 真实 SAM 2.1 冒烟（~45 秒）
```bash
cd "$WIGGLE2CLICK_ROOT"
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
PYTHONPATH="$PEAR_ROOT:$PEAR_ROOT/3rdparty/verl/src:$WIGGLE2CLICK_ROOT" \
"$LIBERO_PYTHON" scripts/smoke_wiggle_pear_env.py \
  --suite libero_goal --task-id 0 --trial-id 0 \
  --tracker sam2 \
  --sam2-ckpt "$SAM2_CHECKPOINT" \
  --gpu 4 \
  --grounding-mode direct_coords \
  --out-dir outputs/smoke_stage1 && echo "STAGE1_OK"
```
**检查点**：
- 输出 `[open] ... image sizes=[(512, 512), (512, 512), (256, 256)]` 且 4 条测试动作无报错；
- 确认 `outputs/smoke_stage1/open_view1.png` 存在且文件大小 `> 50 KB`（排除 EGL 黑屏）。

### Stage 2：0 显存 CPU 端全链路验证（模块导入 + 8×B300 Hydra + `JointGrounderProxy` + 多轨迹 GRPO 优势缩放，~20 秒）
```bash
CUDA_VISIBLE_DEVICES="" \
GPU=b300_8gpu MODEL="$MODEL" RUN=/tmp/b300_stage2_check MAX_MODEL_LEN=45056 \
HYBRID_ENGINE=1 ROLLOUT_GPU_MEM_UTIL=0.62 HYBRID_GPU_MEM_UTIL=0.72 \
PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=False OPTIMIZER_OFFLOAD_STEP=False \
bash -c '
set -euo pipefail
source "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/qwen3_5_9b.sh"
PYTHONPATH="$PEAR_ROOT/pear/utils/sitecustomize:$PEAR_ROOT:$PEAR_ROOT/3rdparty/verl/src:$WIGGLE2CLICK_ROOT" \
"$WORK_DIR/envs/verl/bin/python" - \
  "${MODEL_ARGS[@]}" "${MODEL_ROLLOUT_ARGS[@]}" "${MODEL_TRAINING_ARGS[@]}" \
  "data.train_files=[$PEAR_ROOT/pear/envs/wiggle_libero/configs/libero_gso_all.json]" \
  "data.val_files=[$PEAR_ROOT/pear/envs/wiggle_libero/configs/libero_goal_val.json]" \
  data.max_prompt_length=4096 data.max_response_length=40960 data.train_batch_size=32 \
  actor_rollout_ref.rollout.nnodes="$ROLLOUT_NNODES" actor_rollout_ref.rollout.n_gpus_per_node="$ROLLOUT_GPUS_PER_NODE" \
  actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.max_model_len=45056 +actor_rollout_ref.rollout.limit_images=64 \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="$PEAR_ROOT/pear/envs/wiggle_libero/configs/tool_config.yaml" \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 actor_rollout_ref.actor.optim.lr=7e-7 \
  run_dir=/tmp/b300_stage2_check trainer.n_gpus_per_node="$TRAINER_GPUS_PER_NODE" trainer.nnodes="$TRAINER_NNODES" \
  run_sizes.sessions_per_replica=16 actor_rollout_ref.hybrid_engine=True \
  trainer.v1.separate_async.hybrid_rollout.enable_switch=True \
  actor_rollout_ref.rollout.enable_sleep_mode=True actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.72 \
  << "PYEOF"
import asyncio, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from types import SimpleNamespace
import numpy as np, torch
from hydra import compose, initialize_config_dir
from transformers import AutoProcessor

import pear.trainer.main, pear.trainer.trainer, pear.trainer.replay_buffer
import pear.agent_loop.agent_loop, pear.agent_loop.grounder_proxy, pear.envs.tool, pear.envs.wiggle_libero.env
from pear.trainer.config import RunConfig
from pear.agent_loop.grounder_proxy import JointGrounderProxy
from wiggle2click.vlm import GrounderOnlyBackend

with initialize_config_dir(version_base=None, config_dir=os.path.join(os.environ["PEAR_ROOT"], "pear/configs")):
    cfg = compose(config_name="training", overrides=sys.argv[1:])
RunConfig(cfg).prepare()
assert cfg.trainer.n_gpus_per_node == 4 and cfg.actor_rollout_ref.rollout.n_gpus_per_node == 4
assert cfg.trainer.v1.sampler.max_inflight_sessions == 64

os.environ.update({"WIGGLE_JOINT_GROUNDER": "1", "WIGGLE_GROUNDER_TEMPERATURE": "1.0", "WIGGLE_MAX_GROUNDER_SUBTRAJS": "12"})
processor = AutoProcessor.from_pretrained(os.environ["MODEL"], trust_remote_code=True)
tokenizer = processor.tokenizer
sample_ids = tokenizer.encode(json.dumps({"bbox_2d": [410, 320, 520, 460]}), add_special_tokens=False)

@dataclass
class _TokOut:
    token_ids: list[int]
    log_probs: list[float] | None = None
    routed_experts: object = None
    stop_reason: str | None = "stop"
    extra_fields: dict = field(default_factory=dict)

class _MockMgr:
    async def generate(self, request_id, prompt_ids, sampling_params, image_data=None, **kw):
        assert sampling_params["temperature"] == 1.0 and sampling_params["top_p"] == 1.0 and len(image_data) == 1
        L = len(sample_ids)
        tids = np.tile(np.arange(32, dtype=np.int32), (L, 1)); tids[:, 0] = sample_ids
        tlps = np.full((L, 32), -3.5, dtype=np.float32); tlps[:, 0] = -0.2
        return _TokOut(list(sample_ids), [-0.2] * L, extra_fields={"global_steps": 1, "response_topk_ids": tids, "response_topk_log_probs": tlps})

async def _run():
    JointGrounderProxy._instance = None; JointGrounderProxy._lock = None
    proxy = await JointGrounderProxy.get_or_start(_MockMgr(), tokenizer, processor, SimpleNamespace(prompt_length=4096, topk_log_probs=32, calculate_log_probs=True))
    proxy.register_episode("ep1", record=True)
    b = GrounderOnlyBackend(model="qwen35-9b", base_url="http://127.0.0.1:1/v1", temperature=1.0, timeout=30.0)
    b.set_joint_grounder(proxy.base_url, "ep1")
    img = np.full((512, 512, 3), 128, dtype=np.uint8)
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=2) as pool:
        r1, r2 = await asyncio.gather(
            loop.run_in_executor(pool, b._call_json_single_image, img, "locate box v1", 64),
            loop.run_in_executor(pool, b._call_json_single_image, img, "locate box v2", 64),
        )
    assert r1[0]["bbox_2d"] == [410, 320, 520, 460] and r2[0]["bbox_2d"] == [410, 320, 520, 460]
    subs = proxy.pop_episode("ep1")
    assert len(subs) == 2
    for s in subs:
        s.reward_score = 1.0; s.extra_fields["reward_extra_info"] = {"acc": 1.0}
        d = s.as_dict()
        assert d["rollout_topk_ids"].shape[1] == 32 and s.extra_fields["min_global_steps"] == 1
    await proxy._runner.cleanup()

asyncio.run(_run())
print("STAGE2_OK")
PYEOF
'
```
**预期**：输出 `STAGE2_OK`（零报错，确认 8×B300 Hydra 配置 + Qwen3.5 Processor + 并发双视角 GrounderProxy + 32-head Score Centering 全部畅通）。

### Stage 3：验证 8 卡 Ray Head 资源槽位（~15 秒）
```bash
RAY_DETACH=1 PEAR_ROOT="$PEAR_ROOT" WORK_DIR="$WORK_DIR" MODEL="$MODEL" \
  bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/start_ray_8xb300.sh"

RAY_TMPDIR="/var/tmp/${USER:-$(id -un)}/pear_wiggle_b300/ray" \
  "$WORK_DIR/envs/verl/bin/ray" status | grep -E "GPU|trainer|rollout|wiggle_libero" && echo "STAGE3_OK"
```
**预期**：同时看到 `8.0 GPU`、`4.0 trainer`、`4.0 rollout`、`64.0 wiggle_libero` 并打印 `STAGE3_OK`。

### Stage 4：2-Step 实机冒烟 RL（~10~15 分钟，上线前最后一道门禁）
```bash
SMOKE_RUN="$WORK_DIR/runs/wiggle_b300_smoke"
PEAR_ROOT="$PEAR_ROOT" WORK_DIR="$WORK_DIR" MODEL="$MODEL" \
LIBERO_PYTHON="$LIBERO_PYTHON" SAM2_CHECKPOINT="$SAM2_CHECKPOINT" \
LIBERO_CONFIG_PATH="$LIBERO_CONFIG_PATH" RUN="$SMOKE_RUN" \
EPISODES="$PEAR_ROOT/pear/envs/wiggle_libero/configs/libero_gso_smoke.json" \
BATCH=8 STEPS=2 SAVE_FREQ=2 MAX_ACTOR_CKPT_TO_KEEP=1 WIGGLE_SESSION_CAP=16 \
  bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/run_8xb300.sh"
```

**自动化验收命令（全部满足才算 `STAGE4_OK`）**：
```bash
grep -q "Phase B.1 Joint Planner+Grounder GRPO enabled" "$SMOKE_RUN/train.log" && \
grep -q "JointGrounderProxy listening at" "$SMOKE_RUN/train.log" && \
grep -q "grounder_subtrajs" "$SMOKE_RUN/train.log" && \
grep -q "Phase B.1 joint step batch:" "$SMOKE_RUN/train.log" && \
test -s "$SMOKE_RUN/ckpt/global_step_2/actor/model_world_size_4_rank_3.pt" && \
! grep -qE "Traceback|OutOfMemoryError" "$SMOKE_RUN/train.log" && \
echo "STAGE4_OK"
```
人工/Agent 顺手再瞄一眼 `metrics_*.jsonl` 中最后一行：
- `actor/sc_sampler_head_mass` 与 `actor/sc_train_head_mass` 均 `>= 0.999`（误差 `< 1e-4`）
- `actor/ppo_kl < 1e-3`、`actor/grad_norm < 1.0`、`actor/rollout_corr/rollout_ppl` 在 `1.4~1.7`
- 冒烟通过后删除临时冒烟 checkpoint 释放空间：`rm -rf "$SMOKE_RUN/ckpt"`。

---

## 3. Agent 排错决策树（遇到报错直接查表自动修复）

| 报错 / 现象关键词 | 根因 | Agent 自动修复动作 |
|---|---|---|
| `WeightsUnpickler error` / LIBERO `.init` 加载失败 | PyTorch `>=2.6` 默认 `weights_only=True` | 补 `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`（`run_8xb300.sh` 已默认注入） |
| `gladLoadGL` / `EGL` 初始化失败或截图全黑 | `cuda-compat` 污染 LIBERO 或 `MUJOCO_EGL_DEVICE_ID` 不对 | 确认 `env.py` 已剥离 `cuda-compat`；确认 `/usr/share/glvnd/egl_vendor.d/10_nvidia.json` 存在；测试 `--gpu 0` |
| Grounder 请求 502 / ProxyError / 卡死 | 宿主机 `http_proxy`/`https_proxy` 拦截 `127.0.0.1` | 确保 `NO_PROXY=127.0.0.1,localhost` 且取消导出全局代理 |
| `flash_attn_4` `ImportError` 或 TRT-LLM attention 报错 | 目标机未安装 FA4（例如非 Blackwell 机临时测试） | 直接覆盖启动参数：`ATTN_IMPL='{text_config: flash_attention_3, vision_config: flash_attention_2}' USE_TRTLLM_ATTN=0` |
| `Qwen3_5TrainingKernels` 报 `does not support compute capability` | 非 Hopper/Blackwell 架构测试机 | 追加 `USE_GPU_BACKEND=false` 即可回退通用 PyTorch/Liger 路径 |
| `RolloutKernels` 报 TP 不匹配 | 误开启了 27B 专用的 `Qwen3_5RolloutKernels` | 必须保留 `actor_rollout_ref.rollout.kernels=null` |
| 宿主机 CPU 核数 `< 96` 导致 64 个 LIBERO worker 抢核变慢 | `WIGGLE_SESSION_CAP=64` 超出 CPU 余量 | 按规则降并发：`CAP=$(( ($(nproc) / 2) / 8 * 8 ))`，如 64 核设 `WIGGLE_SESSION_CAP=32`，96 核设 `WIGGLE_SESSION_CAP=48` |
| `CUDA OutOfMemoryError`（若非 288 GB 卡或显存被其他进程占用） | `ROLLOUT_GPU_MEM_UTIL=0.62` / `HYBRID_GPU_MEM_UTIL=0.72` / `OPTIMIZER_OFFLOAD=False` 偏高 | 降 `ROLLOUT_GPU_MEM_UTIL=0.45 HYBRID_GPU_MEM_UTIL=0.60 OPTIMIZER_OFFLOAD=True OPTIMIZER_OFFLOAD_STEP=True` |
| 多进程 SAM 2.1 偶发 CUDA Graph 错 | `WIGGLE_SAM2_CUDAGRAPH_ENC=1` 与多进程 EGL 冲突 | 保持默认 `WIGGLE_SAM2_CUDAGRAPH_ENC=0`（其余 9 项优化仍达 `2.06×` 加速且 0 崩溃） |
| `git apply` 补丁失败 | `$PEAR_ROOT` 不在基准提交或已有未清理改动 | `git -C "$PEAR_ROOT" status` 检查，干净仓库切 `fc50488` 后重跑 `install_pear_bridge.sh` |
| Ray 拒绝调度报 `local_fs_capacity` | 大盘使用率 > 95% | 保持 `RAY_local_fs_capacity_threshold=0.99`（脚本已内置） |

---

## 4. 8×B300（单机 8×288 GB HBM3e）资源分配与一键启动

### 4.1 资源分配拓扑（为什么这样配最快）

Wiggle-to-Click × LIBERO 实测 **Rollout + SAM 2.1/EGL 仿真占 ~80% 墙钟时间，FSDP2 训练仅占 ~20%**。单机 **8×B300（2,304 GB HBM3e）** 的高速配比采用 **「4 卡 Trainer/Hybrid + 4 卡常驻 Rollout/64 路仿真」**：

```mermaid
flowchart LR
  subgraph G03["GPUs 0-3 (4 x 288 GB HBM3e): Trainer + Hybrid Rollout"]
    direction TB
    T_R["Rollout 期 (~85% 时间): 4x TP=1 vLLM (0.72 util = 207 GB/卡)<br/>同时服务 Planner 与 Grounder"]
    T_U["Update 期 (~15% 时间): vLLM Sleep -> FSDP2 Trainer<br/>FSDP=4, Ulysses SP=4, FA4, TOK_PER_GPU=69632, Adam 常驻 HBM"]
    T_R <-->|"sleep/wake (~1.5s) + NVLink5 同步"| T_U
  end

  subgraph G47["GPUs 4-7 (4 x 288 GB HBM3e): 常驻 Standalone Rollout + 64 路仿真池"]
    direction TB
    R_S["4x 常驻 TP=1 vLLM (0.62 util = 178 GB/卡)<br/>Trainer 更新期永不停摆"]
    S_W["64x 热 SAM 2.1 Hiera-Large + 硬件 MuJoCo EGL<br/>WIGGLE_SAM2_GPUS=4,5,6,7 -> 原子轮询严格 16/16/16/16 (~56 GB/卡)"]
  end

  S_W -->|"AgentLoopWorkerTQ + JointGrounderProxy"| R_S
  S_W -->|"负载均衡到全部 8 路 vLLM"| T_R
  T_U -->|"1 次联合 FSDP2 梯度步"| R_S
```

### 4.2 显存与吞吐核算（与 4×H100 对比）

| 卡号 | 角色 | 单卡显存占用（288 GB HBM3e） | 关键加速点 |
|---|---|---|---|
| **GPUs 0–3** | **FSDP2 Trainer** + **Hybrid vLLM** | Rollout 期：`207 GB` vLLM + `18 GB` HBM Adam = **`225/288 GB`**<br>Update 期：`9 GB` 参数 + `18 GB` Adam + `~80 GB` 激活 = **`~110/288 GB`** | • **`OPTIMIZER_OFFLOAD=False`**，Adam 常驻 HBM3e 8 TB/s，彻底消灭 PCIe 瓶颈；<br>• **`FSDP=4, SP=4`** 使 `dp_size=1`，40K 长 Planner 与 350-tok 短 Grounder 零 DP 负载不均；<br>• 零 SAM2/EGL 进程，NCCL 全速无干扰。 |
| **GPUs 4–7** | **4× 常驻 vLLM** + **64× SAM 2.1/EGL** | `178 GB` vLLM (`0.62`) + `56 GB`（16 个 SAM2/EGL × 3.5 GB）= **`234/288 GB`**（余 `54 GB`） | • 与 GPUs 0–3 组成 **8 路 TP=1 vLLM 并行推理**；<br>• **64 并发环境**同时跑 8 组 `rollout.n=8`（4×H100 的 4 倍并发）；<br>• Phase B.1 默认无需额外冻结 Grounder 卡。 |

- **预期吞吐**：`BATCH=32, N=8`（每步 256 Planner + ~2,640 Grounder 子轨迹），预计 **~10–14 分钟/步**（等效样本吞吐约为 4×H100 的 **~8–10×**）。

### 4.3 默认高速一键启动（自动启动 Phase B.1 联合 GRPO，后台防断连）

脚本：[`pear_bridge/recipes/run_8xb300.sh`](../pear_bridge/recipes/run_8xb300.sh)（内部在 Ray 未启动时自动调用 [`pear_bridge/recipes/start_ray_8xb300.sh`](../pear_bridge/recipes/start_ray_8xb300.sh)，**不做任何显卡型号验证**）。

#### 场景 A：全新从基座启动 **Phase B.1（默认）**（推荐生产命令）
```bash
export RUN="$WORK_DIR/runs/wiggle_b300_b1_v1"
mkdir -p "$RUN"

nohup env \
  PEAR_ROOT="$PEAR_ROOT" \
  WORK_DIR="$WORK_DIR" \
  MODEL="$MODEL" \
  LIBERO_PYTHON="$LIBERO_PYTHON" \
  SAM2_CHECKPOINT="$SAM2_CHECKPOINT" \
  LIBERO_CONFIG_PATH="$LIBERO_CONFIG_PATH" \
  RUN="$RUN" \
  RESTART_RAY=1 \
  bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/run_8xb300.sh" \
  >/dev/null 2>&1 < /dev/null &
echo $! > "$RUN/launcher.pid"
echo "LAUNCHED_PID=$(cat "$RUN/launcher.pid") RUN=$RUN"
```

默认生效的核心超参：
- **模式（双模原生 Grounder + 标准安全 Hover）**：`WIGGLE_PURE_AIR_AVOIDANCE=0`（默认保留 `hover_meters=0.11` 与 `PURE_SYSTEM_PROMPT` 避免零样本直线冷启动悬崖；可按需显式设为 `1` 开启实验性 `air_target` 直线避障）、`WIGGLE_JOINT_GROUNDER=1`（Phase B.1 P1 联合 Planner+Grounder GRPO）、`WIGGLE_GROUNDER_FORMAT=hybrid`（实体走 `bbox_2d` 保 0.9 cm 精度，半空避障点走 `point_2d`）、`WIGGLE_GROUNDER_TEMPERATURE=1.0`（与 Trainer `rollout.temperature=1.0` 严格对齐，消除 `score_centering` 温度失配）、`WIGGLE_GROUNDER_ADV_SCALE=2.5`、`WIGGLE_MAX_GROUNDER_SUBTRAJS=12`
- **P1 极线门控、防格式逃税与双向控熵（`XIA-39` + `XIA-41` + Step 125 修复）**：`WIGGLE_DISABLE_EPIPOLAR_OVERLAY=1`（训练期禁画绿线重查且硬隔离 `X-Wiggle-Record: 0`）、`WIGGLE_GROUNDER_EPI_GATING=1`、`WIGGLE_GROUNDER_NEG_CONSISTENT_SCALE=0.05`、`WIGGLE_GROUNDER_EPI_PENALTY=0.65`、`WIGGLE_GROUNDER_PARSE_PENALTY=1.0`（Proxy 逐视角校验严格 JSON/schema，非法格式一律硬罚 `-1.0`，缺失极线反馈的合法单视角置 `0.0`，彻底封死 `has_epi=False` 逃税漏洞）、`WIGGLE_GROUNDER_EPI_TAU=0.22`、`WIGGLE_GROUNDER_ADV_MEAN_CAP=0.0`（Grounder 净优势均值归零防单边偏置）、`ACTOR_ENTROPY_COEFF=0.0`、`ACTOR_USE_KL_LOSS=True`、`ACTOR_KL_LOSS_COEFF=0.002`（`low_var_kl` 双向恒温锚定，同时防止低熵复读与高熵格式漂移）
- **优化**：`BATCH=32`、`N=8`、`ACTOR_LR=1e-6`、`SAVE_FREQ=5`、`MAX_ACTOR_CKPT_TO_KEEP=2`
- **采样**：`WIGGLE_ADAPTIVE_SAMPLING=1`、`WIGGLE_ADAPTIVE_ALPHA=0.5`、`WIGGLE_ADAPTIVE_BETA=1.5`、`WIGGLE_ADAPTIVE_FLOOR=0.15`
- **拓扑**：`HYBRID_ENGINE=1`、`WIGGLE_SESSION_CAP=96`、`ROLLOUT_GPU_MEM_UTIL=0.50`（GPUs 4–7 每卡 24 SAM2 + vLLM ≈ 228/288 GB，零 OOM）、`WIGGLE_SAM2_GPUS=4,5,6,7`、`WIGGLE_MAX_TURN_TOKENS=8192`、`MAX_RESPONSE=40960`

#### 场景 B：从已有 Checkpoint 热启动并重置 Adam 优化器（换大 Batch / 切 Phase B.1 推荐）
```bash
export RUN="$WORK_DIR/runs/wiggle_b300_b1_from_ckpt"
mkdir -p "$RUN/handoff/global_step_0"
# 只软链 actor/（零磁盘复制；不含 data.pt 与 transfer_queue，步数从 Step 1 干净重新计数）
ln -sfn /path/to/old_ckpt/global_step_K/actor "$RUN/handoff/global_step_0/actor"

nohup env \
  PEAR_ROOT="$PEAR_ROOT" \
  WORK_DIR="$WORK_DIR" \
  MODEL="$MODEL" \
  LIBERO_PYTHON="$LIBERO_PYTHON" \
  SAM2_CHECKPOINT="$SAM2_CHECKPOINT" \
  LIBERO_CONFIG_PATH="$LIBERO_CONFIG_PATH" \
  RUN="$RUN" \
  RESUME_FROM="$RUN/handoff/global_step_0" \
  RESET_OPTIMIZER=1 \
  RESTART_RAY=1 \
  bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/run_8xb300.sh" \
  >/dev/null 2>&1 < /dev/null &
echo $! > "$RUN/launcher.pid"
```

#### 场景 C：一键切换常见变体（在上面 `env` 里追加对应变量即可）

| 变体需求 | 追加的环境变量 |
|---|---|
| 纯 4+4 Separate-Async（关闭 Hybrid，vLLM 永不休眠） | `HYBRID_ENGINE=0` |
| 切回 **Phase A**（冻结外部 Grounder `T=0.0`，自动在 GPU 7 起 `0.18`-util Grounder） | `WIGGLE_JOINT_GROUNDER=0 WIGGLE_GROUNDER_TEMPERATURE=0.0 START_GROUNDER=1` |
| 提高 Grounder 梯度权重（从 ~5.8% 提到 ~14%） | `WIGGLE_GROUNDER_ADV_SCALE=3.5` |
| 192+ 核大机冲更高吞吐 `BATCH=64` | `BATCH=64 ACTOR_LR=1e-6 WIGGLE_SESSION_CAP=96` |
| 跑 4 套件全量（加入 `libero_10` 共 40 题） | `EPISODES="$PEAR_ROOT/pear/envs/wiggle_libero/configs/libero_4suite_all.json"` |
| 硬盘空间紧张（`< 260 GB`） | `MAX_ACTOR_CKPT_TO_KEEP=1` |
| 在非 Blackwell 机器上复用本脚本冒烟 | `ATTN_IMPL='{text_config: flash_attention_3, vision_config: flash_attention_2}' USE_TRTLLM_ATTN=0 OPTIMIZER_OFFLOAD=True OPTIMIZER_OFFLOAD_STEP=True` |

#### 场景 D：全量 6-Bucket 全参 SFT（2 Epoch，每 0.5 Epoch 存权重）→ 自动接最新 Phase B.1 Pure-Air RL（300 Step）

若要从原始 `Qwen3.5-9B` 一键串联 **全量 42,243 条 6-Bucket 全参 SFT**（保存 `epoch_0.5` / `epoch_1.0` / `epoch_1.5` / `epoch_2.0`）并自动从 `epoch_2.0` 启动 **300-step Phase B.1 Pure-Air RL**，直接使用统一脚本 `pear_bridge/recipes/run_sft_then_rl_8xb300.sh`，完整集群交接步骤与监控指标见专项手册：[docs/B300_CLUSTER_AGENT_HANDOFF_SFT_RL.md](B300_CLUSTER_AGENT_HANDOFF_SFT_RL.md)。

---

## 5. 上线后巡检与安全停机命令（Agent 验收用）

### 5.1 启动后 5 分钟 / 15 分钟健康巡检
```bash
# 1. 确认训练主进程存活 + 8 卡都在干活 + 磁盘安全
ps -ef | grep -E "[p]ear\.trainer\.main"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
df -h "$RUN"

# 2. 检查核心生命体征日志
grep -E "Phase B\.1|JointGrounderProxy listening|Adaptive difficulty|Loaded model|joint step batch|Adaptive sampler step summary|Saving checkpoint" \
  "$RUN/train.log" | tail -n 25

# 3. 检查异常与报错（应为空）
grep -E "Traceback|RuntimeError|ValueError|OutOfMemoryError|TRAJECTORY_RESTART" \
  "$RUN/train.log" | grep -v "UserWarning" | tail -n 20

# 4. 打印已完成步数的核心指标表
python3 - "$RUN" << 'PYEOF'
import glob, json, sys
rows = []
for p in sorted(glob.glob(f"{sys.argv[1]}/metrics_*.jsonl")):
    for ln in open(p):
        if ln.strip():
            r = json.loads(ln); d = r.get("data", r)
            rows.append((r.get("step", d.get("training/global_step")), d))
print(f"Completed steps: {len(rows)}")
for st, d in rows[-10:]:
    print(
        f"step={st:3d} | macro={100*d.get('training/suite_macro_success/overall',0):5.1f}% "
        f"(goal={100*d.get('training/suite_macro_success/libero_goal',0):4.1f}% "
        f"obj={100*d.get('training/suite_macro_success/libero_object',0):4.1f}% "
        f"spat={100*d.get('training/suite_macro_success/libero_spatial',0):4.1f}%) | "
        f"avg@8={100*d.get('training/filter_groups/avg@n',0):5.1f}% "
        f"all0={100*d.get('training/filter_groups/passrate/zero',0):4.1f}% | "
        f"grd={int(d.get('training/joint_grounder/grounder_subtrajs',0)):4d} "
        f"({100*d.get('training/joint_grounder/grounder_grad_share_est',0):4.1f}%) | "
        f"ppl={d.get('actor/rollout_corr/rollout_ppl',0):.3f} "
        f"gn={d.get('actor/grad_norm',0):.3f} "
        f"kl={d.get('actor/ppo_kl',0):.2e} "
        f"min={d.get('timing_s/step',0)/60:.1f}m"
    )
PYEOF
```

### 5.2 安全停机（绝不误杀其他用户进程或当前 shell）
```bash
# 按精确模式停掉本训练的 trainer / progress_panel / Ray / wiggle_libero 子进程
P1=$(pgrep -f "[p]ear\.trainer\.main.*$RUN" || true)
P2=$(pgrep -f "[p]ear\.monitor\.progress_panel.*$RUN" || true)
[ -n "$P1" ] && kill -TERM $P1 2>/dev/null || true
[ -n "$P2" ] && kill -TERM $P2 2>/dev/null || true
sleep 5
RAY_TMPDIR="/var/tmp/${USER:-$(id -un)}/pear_wiggle_b300/ray" "$WORK_DIR/envs/verl/bin/ray" stop --force || true
sleep 3
P3=$(pgrep -f "[p]ear\.sim\.process.*wiggle_libero" || true)
[ -n "$P3" ] && kill -9 $P3 2>/dev/null || true
```
