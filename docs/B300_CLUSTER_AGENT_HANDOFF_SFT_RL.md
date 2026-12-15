# 8×B300 集群 Agent 交接手册：全量 6-Bucket 全参 SFT (2 Epoch) → 最新修复版 Phase B.1 RL (300 Step)

> **交接对象**：8×B300（8 × 288 GB HBM3e）集群上的执行 Agent / 运维工程师
> **更新日期**：2026-12-10
> **核心目标**：通过**单个统一启动脚本** `pear_bridge/recipes/run_sft_then_rl_8xb300.sh`，在一台 8×B300 节点上端到端自动执行：
> 1. **Stage 0**：校验/自动拉取公开 ModelScope 全量 SFT 数据包（6 个 bucket，42,243 条样本），并自动刷新 PEAR 8 文件补丁（注入 Step 125–129 崩盘修复）与可编辑 `wiggle2click`（含同步后的最新 LIBERO/SAM2 Harness 修复）。
> 2. **Stage 1（全量数据 + 全参 SFT）**：8×B300 DDP + `FP32MasterAdamW`（原生 bf16 前反向 + fp32 master 权重与 Adam 状态，冻结 ViT，全参训练 8.9B LLM），使用 **100% 全部 6 个 bucket 样本**（42,243 条/epoch × 2 epoch = 84,486 条，保留 Fast-RUA Eq. 2 逐 bucket 损失加权），共训 **2 个 epoch**，**每 0.5 epoch 保存一份可直接给 vLLM/PEAR 加载的独立 bf16 HF 权重**：
>    - `$SFT_OUT_DIR/epoch_0.5`
>    - `$SFT_OUT_DIR/epoch_1.0`
>    - `$SFT_OUT_DIR/epoch_1.5`
>    - `$SFT_OUT_DIR/epoch_2.0`
> 3. **Stage 2（最新修复版 Phase B.1 Pure-Air RL）**：SFT 完成后自动释放 8 卡、重启 Ray，直接从 **`$SFT_OUT_DIR/epoch_2.0`** 启动最新版 Phase B.1 联合 Planner+Grounder GRPO（`WIGGLE_PURE_AIR_AVOIDANCE=1`，4 套件全 40 题 `libero_4suite_all.json`），跑满 **300 steps**。

---

## 1. 本次整理包含的关键变更（请先确认已同步到目标分支/代码）

| 模块 | 文件 | 关键改动说明 |
|---|---|---|
| **RL Step 125–129 崩盘根治** | `wiggle2click/vlm.py` | 4 处 `X-Wiggle-Record: 1` 请求全部附带 `X-Wiggle-Expected-Format: bbox_2d \| point_2d` Header |
| **RL Step 125–129 崩盘根治 + Adv 提速** | `pear_bridge/patches/pear_stateful_hooks.patch` | 1) `grounder_proxy.py` 镜像 `vlm.py` 严格校验 `parse_ok`（拦截 ```` ```bbox_2d\n[...] ```` 速记与 schema 错配）并透传真实 `finish_reason`；2) `trainer.py` 堵死 `has_epi=False ⇒ epi_ok=True` 漏洞（四象限分流 + `adv_mean_cap=0.0` + `parse_fail_rate`/`epi_tagged_rate` 遥测），并新增单趟向量化 jagged GRPO `_compute_advantage_fast_grpo`（彻底消除 `O(N^2)` jagged 逐行索引与双次 TransferQueue/dense padding 往返，单步 `Adv` 耗时从 `~360s` 降至 `<5s`，数学 100% 等价） |
| **RL 稳定默认超参** | `pear_bridge/recipes/run_8xb300.sh` | `WIGGLE_STATELESS_PLANNER=1`（每轮 Planner 仅喂 `[system, 最新 3 图 + Execution history]`，100% 对齐单轮 SFT 与评测、彻底消除 30–48 图多轮堆图偏移并解锁 `WIGGLE_MAX_TURNS=24` / `MAX_RESPONSE=8192`）、`ROLLOUT_TEMP=1.0`（Planner、Grounder、Trainer IS/score-centering 严格统一温度）、`BATCH=32`（保留大 batch 稳梯度）、`WIGGLE_ADAPTIVE_SAMPLING=0`（均匀 40 题采样、保留 DAPO `filter_groups` 零方差组过滤）、`ACTOR_LR=2e-6`、`ACTOR_ENTROPY_COEFF=0.0`、`ACTOR_USE_KL_LOSS=True`、`ACTOR_KL_LOSS_COEFF=0.002` (`low_var_kl`)、`WIGGLE_GROUNDER_PARSE_PENALTY=1.0`、`WIGGLE_GROUNDER_ADV_MEAN_CAP=0.0` |
| **SFT→RL 零 Harness 鸿沟** | `wiggle2click/{agent.py,discovery.py,tracker.py}` | 同步与 1,400-ep SFT 采集及 54% LIBERO-1000 评测一致的无任务特权修复（旋转后局部 ROI 指尖重锚、`_init_J_tcp` 防 Broyden 漂移、`was_closed_before` 释放后退、远端指尖 band + 连通域防抹除、Triton 3.x `globals()["tl"]=tl`、SAM2 淹没掩码局部质心保护） |
| **全量全参多源 SFT** | `scripts/sft_data/schedule.py`<br>`scripts/train_multisource_sft.py` | 新增 `--use-all-pool`（100% 吃满 6 个 bucket 全部 42,243 条样本/epoch，不截断 `vqa_distill`）、`--train-mode full`（`FP32MasterAdamW` 杜绝 `lr=1e-5` bf16 下溢，且无需安装 `peft`）、`--save-every-epochs 0.5`（精确保存 `epoch_0.5 / 1.0 / 1.5 / 2.0` 独立 bf16 HF 权重）、`--dry-run` 零卡计划校验 |
| **补丁升级幂等化** | `scripts/install_pear_bridge.sh` | 默认 `REFRESH_PATCH=1`：检测到旧版 `pear_stateful_hooks.patch` 时自动仅重置 8 个补丁文件并打入最新版，绝不再因旧补丁冲突报错 |
| **单脚本串联入口** | `pear_bridge/recipes/run_sft_then_rl_8xb300.sh` | 一键跑通 Stage 0（数据校验/拉取 + 补丁刷新）→ Stage 1（8×B300 全量全参 SFT 2 epoch）→ Stage 2（从 `epoch_2.0` 起最新 RL 300 step） |
| **新版 LIBERO 全量评测** | `scripts/eval_pure_air_1000ep_pool.py`<br>`pear_bridge/recipes/eval_libero_full_8xb300.sh` | 完全去耦的 Pure-Air（`hover=0.0` + `hybrid` Grounder + 真实 SAM 2.1）多卡并发评测池 + 8×B300 全量评测脚本（默认 **4 套件 × 10 题 × 50 trials = 2,000 eps 全量 LIBERO**，支持 `N_TRIALS=25` 跑 1,000-ep、支持批量扫 SFT `epoch_0.5..2.0` 与自动合并导出 PEAR RL FSDP2 `global_step_K` 权重，自动生成跨权重对比总表 `LIBERO_FULL_COMPARISON.md`） |

---

## 2. 全量 SFT 数据分布与格式（自动拉取，无需 Token）

- **公开 ModelScope 仓库**：`BnyangZzz/wiggle-pure-air-sft-1400-cotrain-v1`（压缩 `9.29 GB`，解压后 `9.6 GB`；零特权种子、零缺图审计 `missing_images=0`）。
- **解压目录结构（`$DATA_ROOT`）**：
  - `$DATA_ROOT/wiggle_pure_air_sft_merged_1400/`（`8.1 GB`）：`planner_sft.jsonl` + `grounder_sft.jsonl` + `images/`
  - `$DATA_ROOT/wiggle_general_cotrain_v1/`（`1.5 GB`）：`bucket_nat_grounding.jsonl`、`bucket_vqa_distill.jsonl`、`bucket_cua_grounding.jsonl`、`bucket_cua_traj.jsonl` + `images/`
- **6-Bucket 全量分配（`--ablation A3 --use-all-pool`）**：

| Bucket | 来源构成 | 原始池样本数 / Epoch | 总 Token (`Qwen3.5-9B`) | `enable_thinking` | Fast-RUA Eq.2 Loss 权重 |
|---|---|---:|---:|:---:|---:|
| `robot_planner` | LIBERO v7 800 eps (4 套件各 200) + SimplerEnv 300 eps + RoboTwin 2.0 双臂 300 eps | **11,025** | 29.50M | `True` | **0.35** |
| `robot_grounder` | 极线一致双视角 Grounder（LIBERO 9,802 + Simpler 1,406 + RoboTwin 1,510） | **12,718** | 4.40M | `False` | **0.20** |
| `nat_grounding` | 通用自然图像 Grounding（`bbox_2d` / `point_2d`） | **6,000** | 3.26M | `False` | **0.15** |
| `vqa_distill` | 通用多模态推理 / VQA（全量 8,500 不截断） | **8,500** | 8.34M | `False` | **0.15** |
| `cua_traj` | GUI / Computer-Use 多步轨迹 | **1,500** | 2.04M | `False` | **0.10** |
| `cua_grounding` | GUI / Computer-Use 2D 定位 | **2,500** | 2.39M | `False` | **0.05** |
| **合计 / Epoch** | **6 个正交 Bucket 全量使用** | **42,243** | **49.94M** | — | **1.00** |

> **调度与保存步数参考（8 GPUs, `grad_accum=8`, `eff_bs=64`, `epochs=2`, `--use-all-pool`）**：
> - 每个 epoch 约 **`661`** 个 optimizer step（2 epoch 共 **`1,322`** step，约 `100M` tokens）。
> - 4 个独立 bf16 HF checkpoint 保存点：**`epoch_0.5` (~step 330)**、**`epoch_1.0` (~step 661)**、**`epoch_1.5` (~step 991)**、**`epoch_2.0` (~step 1322)**。
> - 每卡显存占用约 **`160–175 GB / 288 GB`**（含 bf16 模型 19G + fp32 master/m/v 107G + DDP grad 18G + 无 grad-ckpt 激活 20–25G，余量 >110 GB）；预计 Stage 1 全程 **~50–80 分钟**。

---

## 3. 集群 Agent 标准执行流程（严格按顺序）

### Step 1：确认节点资源、磁盘余量与路径变量

```bash
# 1. 确认 8 张 B300 空闲且没有残留训练进程
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
ps -ef | grep -E "[p]ear\.trainer\.main|[t]rain_multisource_sft" || true

# 2. 磁盘空间硬门禁：建议目标分区剩余 >= 400 GB
#    （数据 10G + 4 份 SFT HF 权重 74G + RL 2 份 FSDP2 权重 220G ≈ 310-350 GB）
#    若剩余在 250-380 GB，请额外传 RL_MAX_ACTOR_CKPT_TO_KEEP=1（总峰值降至 ~230 GB）
df -h /data /workspace . 2>/dev/null || df -h
```

根据集群真实目录导出核心路径（请按集群实际挂载点替换右侧路径）：

```bash
export WIGGLE2CLICK_ROOT="/path/to/wiggle2click"                # 已更新到最新代码的本仓库
export PEAR_ROOT="/path/to/pear"                               # mit-han-lab/pear 仓库
export WORK_DIR="/path/to/pear_work"                           # 含 envs/verl 的工作目录
export BASE_MODEL="/path/to/checkpoints/Qwen3.5-9B"            # 原始 Qwen3.5-9B HF 目录
export DATA_ROOT="/path/to/datasets"                           # 将存放 wiggle_pure_air_sft_merged_1400 & wiggle_general_cotrain_v1
export LIBERO_PYTHON="/path/to/envs/libero/bin/python"         # LIBERO + SAM 2.1 独立 Python
export SAM2_CHECKPOINT="/path/to/weights/sam2.1_hiera_large.pt"
export LIBERO_CONFIG_PATH="${HOME}/.libero"
export RUN_ROOT="${WORK_DIR}/runs/wiggle_full_sft_2ep_then_rl_300_$(date +%Y%m%d)"
```

### Step 2：前置验收（零卡检查补丁、单测与数据计划，耗时 < 2 分钟）

```bash
# 2.1 若数据尚未下载，先确认 modelscope CLI 可用（若集群无 modelscope 可直接 pip install modelscope）
#     若集群离线，请先将 BnyangZzz/wiggle-pure-air-sft-1400-cotrain-v1 拷贝并解压到 $DATA_ROOT 后设置 AUTO_DOWNLOAD_DATA=0
command -v modelscope || "$WORK_DIR/envs/verl/bin/python" -c "import modelscope; print(modelscope.__file__)" \
  || echo "NOTE: 若 DATA_ROOT 尚未解压，请先安装 modelscope: $WORK_DIR/envs/verl/bin/pip install modelscope"

# 2.2 刷新 PEAR 8 文件补丁 + 可编辑安装最新 wiggle2click（自动覆盖旧版 B300 补丁）
REFRESH_PATCH=1 bash "$WIGGLE2CLICK_ROOT/scripts/install_pear_bridge.sh" \
  "$PEAR_ROOT" "$WORK_DIR" "$LIBERO_PYTHON"

# 2.3 验证最新 Step-125 补丁代码已到位（必须看到 parse_ok / parse_failed_subtrajs / X-Wiggle-Expected-Format）
grep -n "parse_failed_subtrajs\|untagged_valid_subtrajs" "$PEAR_ROOT/pear/trainer/trainer.py" | head -n 6
grep -n "_validate_grounder_response" "$PEAR_ROOT/pear/agent_loop/grounder_proxy.py" | head -n 4
grep -n "X-Wiggle-Expected-Format" "$WIGGLE2CLICK_ROOT/wiggle2click/vlm.py" | head -n 6

# 2.4 跑全量仓库单元测试（应 100% PASS）
PYTHONPATH="$WIGGLE2CLICK_ROOT" "$WORK_DIR/envs/verl/bin/python" -m pytest -q "$WIGGLE2CLICK_ROOT/tests/"

# 2.5 （可选）零卡 Dry-Run 检查 6-Bucket 全量数据与 4 个 0.5-epoch checkpoint 计划
#     如数据尚未下载，本步也会自动从公开 ModelScope 下载并完成 SHA256 + 0 缺图校验！
SFT_DRY_RUN=1 INSTALL_BRIDGE=0 \
  PEAR_ROOT="$PEAR_ROOT" WORK_DIR="$WORK_DIR" BASE_MODEL="$BASE_MODEL" \
  DATA_ROOT="$DATA_ROOT" RUN_ROOT="$RUN_ROOT" \
  bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/run_sft_then_rl_8xb300.sh"
```

确认 Dry-Run 输出中看到：
- `Pool sizes : {'robot_planner': 11025, 'robot_grounder': 12718, 'nat_grounding': 6000, 'cua_grounding': 2500, 'cua_traj': 1500, 'vqa_distill': 8500} (sum=42243)`
- `Checkpoints : step 330 -> epoch_0.5, step 661 -> epoch_1.0, step 991 -> epoch_1.5, step 1322 -> epoch_2.0`

### Step 3：单脚本后台一键启动（全量全参 SFT 2 Epoch → 自动接最新 RL 300 Step）

> **注意**：务必用 `nohup ... </dev/null >/dev/null 2>&1 &` 彻底脱离终端，避免 SSH 断开中断流水线。日志会自动落盘到 `$RUN_ROOT/pipeline.log`、`$RUN_ROOT/sft.log` 与 `$RUN_ROOT/rl_phase_b1_from_epoch_2.0_300steps/train.log`。

```bash
mkdir -p "$RUN_ROOT"
nohup env \
  PEAR_ROOT="$PEAR_ROOT" \
  WORK_DIR="$WORK_DIR" \
  BASE_MODEL="$BASE_MODEL" \
  DATA_ROOT="$DATA_ROOT" \
  LIBERO_PYTHON="$LIBERO_PYTHON" \
  LIBERO_CONFIG_PATH="$LIBERO_CONFIG_PATH" \
  SAM2_CHECKPOINT="$SAM2_CHECKPOINT" \
  RUN_ROOT="$RUN_ROOT" \
  SFT_EPOCHS=2 \
  SFT_SAVE_EVERY_EPOCHS=0.5 \
  SFT_USE_ALL_POOL=1 \
  SFT_TRAIN_MODE=full \
  SFT_LR=1e-5 \
  SFT_GRAD_ACCUM=8 \
  RL_STEPS=300 \
  RL_SAVE_FREQ=10 \
  RL_MAX_ACTOR_CKPT_TO_KEEP=2 \
  bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/run_sft_then_rl_8xb300.sh" \
  </dev/null >"$RUN_ROOT/launcher_stdout.log" 2>&1 &
echo $! > "$RUN_ROOT/pipeline.pid"
echo "Pipeline launched! PID=$(cat "$RUN_ROOT/pipeline.pid") | RUN_ROOT=$RUN_ROOT"
```

> **断点续跑提示**：
> - 如果 Stage 1 SFT 已经完成（存在 `$SFT_OUT_DIR/epoch_2.0/SFT_DONE.txt`），重跑上述同一命令（保持相同 `RUN_ROOT`）会自动跳过 SFT 直接进入 Stage 2 RL（由默认 `SKIP_SFT_IF_DONE=1` 控制）。
> - 如果后续想改从 `epoch_1.0` 或 `epoch_1.5` 另起一组 RL 对照实验，只需覆盖 `RL_INIT_TAG=epoch_1.0`（或 `RL_INIT_MODEL=/path/to/epoch_1.5`）并设 `SKIP_SFT_IF_DONE=1` 即可。

---

## 4. 巡检与异常判定红线（集群 Agent 必看）

### 4.1 Stage 1（SFT 阶段，预计 0–80 分钟）巡检

```bash
# 查看 SFT 实时训练进度、各 bucket loss 与显存
tail -n 30 "$RUN_ROOT/sft.log"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
ls -lh "$RUN_ROOT/sft_full_a3_2ep"/epoch_* 2>/dev/null || true
```

**SFT 健康基准**：
- `[Sanity:...]` 6 个 bucket 的 `sup_tok > 0`，`robot_planner` 开头含 `<think>` 或合法 CoT，`robot_grounder` 开头含 `{"bbox_2d"` / `{"point_2d"`。
- `wloss` 应从 `~1.0` 平滑收敛至 `~0.20–0.32`，`robot_planner` 降至 `<0.10`，`robot_grounder` 降至 `<0.30`，`gnorm` 稳定在 `0.3–2.5`，**0 次 NaN / OOM**。
- 结束时必须看到 4 个完整目录：`epoch_0.5`、`epoch_1.0`、`epoch_1.5`、`epoch_2.0`（每个约 `18.5 GB`，含 `config.json`、`model-*.safetensors`、`chat_template.jinja`、`SFT_CKPT_META.json`）。
- **显存兜底**：万一遇到超长样本触发 OOM（极低概率），改传 `SFT_GRAD_CKPT_FLAG=""`（开启梯度检查点，显存从 ~170 GB 降到 ~145 GB）重跑即可。

### 4.2 Stage 2（RL 阶段，300 Steps）巡检与 Step-125 防崩盘指标

```bash
RL_DIR="$RUN_ROOT/rl_phase_b1_from_epoch_2.0_300steps"

# 1. 确认 RL 主进程与 8 卡均存活
ps -ef | grep -E "[p]ear\.trainer\.main"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
df -h "$RL_DIR"

# 2. 打印核心 RL + 防崩盘遥测指标（含 4 套件 SR、parse_fail_rate、epi_tagged_rate、entropy、kl_loss）
python3 - "$RL_DIR" << 'PYEOF'
import glob, json, sys
rows = []
for p in sorted(glob.glob(f"{sys.argv[1]}/metrics_*.jsonl")):
    for ln in open(p):
        if ln.strip():
            r = json.loads(ln); d = r.get("data", r)
            rows.append((r.get("step", d.get("training/global_step")), d))
print(f"Completed RL steps: {len(rows)}")
for st, d in rows[-15:]:
    print(
        f"step={int(st):3d} | macro={100*d.get('training/suite_macro_success/overall',0):5.1f}% "
        f"(G={100*d.get('training/suite_macro_success/libero_goal',0):4.1f}% "
        f"O={100*d.get('training/suite_macro_success/libero_object',0):4.1f}% "
        f"S={100*d.get('training/suite_macro_success/libero_spatial',0):4.1f}% "
        f"10={100*d.get('training/suite_macro_success/libero_10',0):4.1f}%) | "
        f"grd={int(d.get('training/joint_grounder/grounder_subtrajs',0)):4d} "
        f"pfail={100*d.get('training/joint_grounder/parse_fail_rate',0):4.1f}% "
        f"epitag={100*d.get('training/joint_grounder/epi_tagged_rate',0):4.1f}% | "
        f"ent={d.get('actor/entropy',0):.3f} "
        f"kl_loss={d.get('actor/kl_loss',0):.4f} "
        f"gn={d.get('actor/grad_norm',0):.3f} "
        f"min={d.get('timing_s/step',0)/60:.1f}m"
    )
PYEOF
```

**RL 必须盯紧的 4 条防崩盘红线**：
1. **`WIGGLE_PURE_AIR_AVOIDANCE=1` 确认生效**：在 `$RL_DIR/train.log` 启动参数里确认 `WIGGLE_PURE_AIR_AVOIDANCE='1'`、`ACTOR_ENTROPY_COEFF='0.0'`、`ACTOR_USE_KL_LOSS='True'`、`ACTOR_KL_LOSS_COEFF='0.002'`。
2. **`parse_fail_rate` 应保持 `< 2%`**：若连续 3 步 `> 5%`，立即检查 `$RL_DIR/sim/` 下的 Grounder 原始输出并汇报。
3. **`actor/entropy` 应稳定不单调发散**：旧实验因 `entropy_coeff=0.0002` + 无 KL 导致 `0.506 → 1.153` 发散；新实验开启 `entropy_coeff=0.0` + `kl_loss=0.002`，若 `actor/entropy` 异常飙升 `> 0.85` 或跌穿 `0.05`（出现复读），立即报警汇报。
4. **`epi_tagged_rate` 应 `> 85%`**（正常双视角均有有效坐标并带极线校验标签）。

---

## 5. 安全停机命令（绝不误杀其他任务）

```bash
# 1. 停止外层流水线 + SFT（若在 SFT 阶段）
[ -f "$RUN_ROOT/pipeline.pid" ] && kill -TERM "$(cat "$RUN_ROOT/pipeline.pid")" 2>/dev/null || true
P_SFT=$(pgrep -f "[t]rain_multisource_sft\.py.*$RUN_ROOT" || true)
[ -n "$P_SFT" ] && kill -TERM $P_SFT 2>/dev/null || true

# 2. 停止 RL Trainer / Progress Panel / Ray / WiggleLibero 子进程（若在 RL 阶段）
RL_DIR="$RUN_ROOT/rl_phase_b1_from_epoch_2.0_300steps"
P1=$(pgrep -f "[p]ear\.trainer\.main.*$RL_DIR" || true)
P2=$(pgrep -f "[p]ear\.monitor\.progress_panel.*$RL_DIR" || true)
[ -n "$P1" ] && kill -TERM $P1 2>/dev/null || true
[ -n "$P2" ] && kill -TERM $P2 2>/dev/null || true
sleep 5
RAY_TMPDIR="/var/tmp/${USER:-$(id -un)}/pear_wiggle_b300/ray" "$WORK_DIR/envs/verl/bin/ray" stop --force || true
sleep 3
P3=$(pgrep -f "[p]ear\.sim\.process.*wiggle_libero" || true)
[ -n "$P3" ] && kill -9 $P3 2>/dev/null || true
```

---

## 6. Stage 3：LIBERO 全量评测（2,000 eps 官方全量 / 1,000 eps 快速协议）

训练完成后（或 SFT 完成后单独评估各 `epoch_0.5 / 1.0 / 1.5 / 2.0` 与最终 RL 权重），使用 **`pear_bridge/recipes/eval_libero_full_8xb300.sh`** 在 8×B300 上一键并发评测：

- **默认全量协议**：`4 suites (libero_spatial, libero_object, libero_goal, libero_10) × 10 tasks × 50 official trials = 2,000 episodes`（严格 Pure-Air：`hover=0.0`、`PURE_AIR_SYSTEM_PROMPT`、`hybrid` Grounder、真实 SAM 2.1、`T=0.0`、`max_turns=24`、`max_tokens=4096`）。
- **8×B300 并发架构**：每卡 1 路 TP=1 vLLM（`0.42` util ≈ `121 GB`）+ 10 路持久化真实 SAM 2.1 / EGL worker（80 worker 并行，全量 2,000 eps 约 **10–15 分钟/权重**），支持断点续评。
- **自动兼容 SFT 与 RL 权重**：SFT 独立 HF 权重直接起 vLLM；PEAR RL FSDP2 权重（`ckpt/global_step_K`）自动调用 `verl.model_merger` 合并导出到 `$OUT_ROOT/_exported_hf/` 后再评测。

### 6.1 一键评测全部 4 份 SFT 权重 + 最终 RL 权重（生成论文对比总表）

```bash
EVAL_OUT="${RUN_ROOT}/eval_libero_full_2000ep"
mkdir -p "$EVAL_OUT"

nohup env \
  PEAR_ROOT="$PEAR_ROOT" \
  WORK_DIR="$WORK_DIR" \
  BASE_MODEL="$BASE_MODEL" \
  LIBERO_PYTHON="$LIBERO_PYTHON" \
  LIBERO_CONFIG_PATH="$LIBERO_CONFIG_PATH" \
  SAM2_CHECKPOINT="$SAM2_CHECKPOINT" \
  SFT_OUT_DIR="${RUN_ROOT}/sft_full_a3_2ep" \
  MODELS="${RUN_ROOT}/rl_phase_b1_from_epoch_2.0_300steps/ckpt/global_step_300" \
  OUT_ROOT="$EVAL_OUT" \
  N_TRIALS=50 \
  STOP_RAY=1 \
  bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/eval_libero_full_8xb300.sh" \
  </dev/null >"$EVAL_OUT/launcher_stdout.log" 2>&1 &
echo $! > "$EVAL_OUT/eval.pid"
```

### 6.2 单独评测某一份权重 / 切到 1,000-ep 快速协议

```bash
# 仅评单个权重（例如 epoch_2.0 或 global_step_300），N_TRIALS=25 为 1,000-ep 快速协议，N_TRIALS=50 为 2,000-ep 全量
PEAR_ROOT="$PEAR_ROOT" WORK_DIR="$WORK_DIR" BASE_MODEL="$BASE_MODEL" \
LIBERO_PYTHON="$LIBERO_PYTHON" SAM2_CHECKPOINT="$SAM2_CHECKPOINT" \
MODEL="${RUN_ROOT}/sft_full_a3_2ep/epoch_2.0" \
OUT_ROOT="${RUN_ROOT}/eval_ep2_1000ep" \
N_TRIALS=25 \
  bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/eval_libero_full_8xb300.sh"
```

评测完成后直接查看跨权重论文总表与逐题明细：
- 跨权重总表：`$EVAL_OUT/LIBERO_FULL_COMPARISON.md` & `LIBERO_FULL_COMPARISON.json`
- 单权重 40 题明细：`$EVAL_OUT/<ckpt_label>/BENCHMARK_REPORT.md` & `summary_report.json`
- 失败案例诊断视频（每题最多 2 个）：`$EVAL_OUT/<ckpt_label>/<suite>/tXX/fail_trial_YY.mp4`

---

## 7. 双机 2×8×B300 纯异步分离 RL（`HYBRID_ENGINE=0`，推荐 ~3× 加速）

如果有 **2 台 8×B300（16 卡）** 且节点间共享 `PEAR_ROOT` / `WORK_DIR` / `MODEL` / `RUN`、内网 TCP+NCCL 互通，直接使用一键多机脚本 **`pear_bridge/recipes/run_2x8xb300.sh`**（底层调用 `start_ray_multinode_b300.sh` + `run_8xb300.sh`）：

- **拓扑**：
  - **Node 0（Trainer + Ray Head，8×B300）**：`FSDP2=8, Ulysses SP=4 (dp=2)`，参数/Adam/Ref 全常驻 HBM3e（零 CPU offload、零 vLLM sleep/wake）；
  - **Node 1（纯 Rollout + 仿真，8×B300）**：8 路常驻 TP=1 vLLM（`0.52` util ≈ `150 GB/卡`）+ **128 路热驻留 SAM 2.1/EGL worker**（`16/卡` ≈ `58 GB/卡`，覆盖全部 `0..7` 卡），24 小时不间断采样、**彻底消灭 `Switch wait`**；
  - **多机适配已完成**：`JointGrounderProxy` 自动探测多机并绑定 `0.0.0.0` + 广播 `ray.util.get_node_ip_address()`、`vlm.py` 跨机请求禁用环境代理（`trust_env=False`）、SAM 2.1 轮询锁与 Triton/Inductor/EGL cache 全部落到每台机本地盘（`$LOCAL_DIR` / `/tmp`）。
- **默认超参**：`BATCH=32`、`N=8`、`ACTOR_LR=3e-6`、`ACTOR_USE_KL_LOSS=True (0.002 low_var_kl)`、`ACTOR_ENTROPY_COEFF=0.0`、`WIGGLE_PURE_AIR_AVOIDANCE=1`、`WIGGLE_STATELESS_PLANNER=1`、`WIGGLE_ADAPTIVE_SAMPLING=0`、`WIGGLE_MAX_TURNS=24`、`EPISODES=libero_4suite_all.json`。

### 7.1 AIDI / Slurm 统一多机作业（两台机执行完全同一条命令）

调度器自动注入 `RANK` / `NODE_RANK`、`WORLD_SIZE` / `NNODES`、`MASTER_ADDR` 时，在两台机上跑同一命令即可：

```bash
PEAR_ROOT="$PEAR_ROOT" \
WORK_DIR="$WORK_DIR" \
MODEL="${RUN_ROOT}/sft_full_a3_2ep/epoch_2.0" \
LIBERO_PYTHON="$LIBERO_PYTHON" \
LIBERO_CONFIG_PATH="$LIBERO_CONFIG_PATH" \
SAM2_CHECKPOINT="$SAM2_CHECKPOINT" \
RUN="${RUN_ROOT}/rl_2x8xb300_from_epoch2_lr3e6" \
  bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/run_2x8xb300.sh"
```

### 7.2 手动两台机启动

```bash
# Node 0 (Trainer / Ray Head)
NODE_ROLE=trainer PEAR_ROOT="$PEAR_ROOT" WORK_DIR="$WORK_DIR" \
MODEL="${RUN_ROOT}/sft_full_a3_2ep/epoch_2.0" LIBERO_PYTHON="$LIBERO_PYTHON" \
SAM2_CHECKPOINT="$SAM2_CHECKPOINT" RUN="${RUN_ROOT}/rl_2x8xb300_from_epoch2_lr3e6" \
  bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/run_2x8xb300.sh"

# Node 1 (Rollout + Sim，填 Node 0 内网 IP)
NODE_ROLE=rollout HEAD_ADDRESS="<node0_ip>:6379" \
PEAR_ROOT="$PEAR_ROOT" WORK_DIR="$WORK_DIR" \
  bash "$WIGGLE2CLICK_ROOT/pear_bridge/recipes/run_2x8xb300.sh"
```


