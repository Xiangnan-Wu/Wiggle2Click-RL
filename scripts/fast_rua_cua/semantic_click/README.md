# 标定版 CUA 与 Fast-RUA 数据管线

本版从 `experiment/rl-v2-credit` 的 `f2e8b44e41ec918ed269c35783e04abc2fdd7b75` 分出。训练导出与在线推理共用 `wiggle2click/semantic.py` 的动作校验、Planner 提示词、历史格式与双图定位问题。

## 执行协议

- Planner 看带 L、R、W、TCP 标记的两个固定视角、腕部图、夹爪状态及完整执行历史。只执行最终回答中的单个动作。独立 reasoning 字段里的 JSON 无法触发执行。
- `click` 只能提供自然语言 `target` 和 `grounder_mode`。两种模式都用双指中点。`air` 表示空间点，`object` 表示物体或容器上的操作点。一次请求联合输入两张当前原图，答案为 `{"v1":{"point_2d":[x1,y1]},"v2":{"point_2d":[x2,y2]}}`。坐标是 0 至 1000 的整数。解析失败或极线检验拒绝时不移动。
- `rotate` 从 `angle_deg`、`wrist_direction_v1`、`wrist_direction_v2` 三选一。转换时只在夹爪朝下时提取 yaw。需要第二个视角时，先执行第一步，再用当前姿态求下一步。
- `drag` 沿 VIEW 1 的单位方向从当前位置推拉 5 至 35 整厘米。`gripper` 仅改变开闭，离开目标需要显式 `click(air)`。`done` 表示结束。
- `CalibratedHand` 使用 LIBERO Panda 的固定相机参数、夹爪开度、末端位姿和指尖局部偏移。通过虚拟扰动求投影雅可比。控制器不执行实体晃动，不启动 SAM2。原生 Fast-RUA 教师仍使用自己的深度与 SAM3，转换器在离线验收时会读取模拟器状态。不要将整条数据生产链描述为纯 RGB 或无标定。

## 采集和转换

入口是 `pipeline.py`。从已有 Fast-RUA 部署目录运行。以下 Bash 示例中 `repo` 指本版代码根目录。现有 A100 的工作目录是 `/DATA/wxn/pear_work/fast_rua_cua_1220`，`env.sh` 设置好 LIBERO Python、OSMesa、资源与本地 Python 路径。

```bash
repo=/path/to/Wiggle2Click-RL
cd /DATA/wxn/pear_work/fast_rua_cua_1220
source env.sh
c="$repo/scripts/fast_rua_cua/semantic_click"
export W2C_PROCESSOR=/DATA/wxn/checkpoints/Qwen3.5-9B
export PYTHONPATH="$repo:$repo/scripts:$c:$c/calibrated:$PYTHONPATH"
```

新部署需要项目的 LIBERO、Fast-RUA harness 源码、Qwen3.5 处理器、原生教师服务和 SFT4500 初态证据。已有 `bridge`、`audit/state_join.csv` 时跳过以下两行。生成的 bridge 副本会记录每次控制动作、位姿、初态哈希和动作分段。已有 bridge 目录不会被覆盖。

```bash
"$py" "$c/prepare_bridge.py"  # 从当前目录的 fast/harness 生成 bridge
"$py" "$c/coverage_audit.py" /path/to/Wiggle2Click_SFT4500_Initial_State_Coverage_Evidence.zip audit
```

仅复查已有教师轨迹时，无需启动模型服务。`--episode` 指向含有 `teacher.json`、`stats.json`、`motion.jsonl` 及 LIBERO 子目录的原生回合。每次使用新输出目录。

```bash
"$py" "$c/pipeline.py" --episode /path/to/long00 --output runs/check01 --replay-only
```

全流程使用本机 Fast-RUA-27B-RL 的 vLLM 服务，默认端口 29470。新采样还需要本机 SAM3 服务，默认端口 29171。可通过 `RUA_PORT`、`SAM3_PORT`、`ANN_PORT` 指定端口。权重版本读自 `RUA_REVISION` 或部署目录的 ModelScope 文件清单 `tmp/list`。通过重复 `--task` 或 `--episode` 提交多个回合，`--workers` 控制同时处理的回合数。采集输入按名称、suite、任务号、初态号指定。以下为接口示例。

```bash
"$py" "$c/pipeline.py" --task goal00:libero_goal:0:20 --task long00:libero_10:0:7 \
    --workers 2 --output runs/sample01 --check-harness
```

1. 过滤 Val400 和预留初态，核对教师模型、成功标记、低层动作回放与初态哈希。
2. 用标定投影转换轨迹，在全新环境回放。检查接触、落点、任务终态和松爪后的 40 步稳定性。稳定性检查不写进训练动作。
3. 反向标注教师每轮只看本次动作前后三张图、执行事实、此前历史和动作前的目标进度。使用首次返回的英文目标和动作说明，不指定词数。双图真值来自已执行的示范，不调用学生重新预测。教师专用的目标圈、后帧和模拟器任务判定不输入学生。
4. 用真实训练加载器检查图像数、4096 token 上限、监督区间与答案。可选的 `--check-harness` 把保存的回答送入评测器，逐一对比请求的图像和文本，再核对任务成功与极线拒绝数。这只能验证接口一致性。
5. 根目录 `manifest.json` 记录各回合的 `planner`、`grounder` 和 `pose3d` 数量。部分回合失败时仍成对发布通过验收的回合，进程退出码为非零。`replay/data` 及 `raw*` 是物理回放和诊断的中间结果，其中可能有占位描述、内部坐标与单图记录。

## 一次采集，成对导出 CUA 和 3D Pose

常规 `pipeline.py` 命令默认同时导出两套数据。每个通过的 CUA Planner 决策对应一条 Pose 动作，两套数据共享回合 ID、初态哈希、轮次和动作前的三张图。Pose 从已有 CUA 回放取值，不追加仿真或教师调用。训练时在 `scripts/train_multisource_sft.py` 中选择一个根目录。

| 数据 | `--robot-dataset-dir` | 内容 |
| --- | --- | --- |
| CUA | `runs/sample01/sft` | 原有 Planner 和双图 Grounder。每个 click 对应一条 Grounder 样本。 |
| 3D Pose | `runs/sample01/sft/pose3d` | `planner_sft.jsonl` 只监督七维 JSON，关闭思考，无 Grounder。`trajectories.jsonl` 每行一个回合，保留逐步动作及来源索引供核对。 |

Pose 输入为任务、当前两张外部标记图和腕部图、当前夹爪位姿、上次开闭指令、实测开度及全部历史七维动作。输入不含 CUA 目标描述、后帧、任务判定或教师信息。两套数据优先用硬链接共享图片，请按只读文件使用。

输出为 `{"action":[x,y,z,roll,pitch,yaw,kb]}`。位置是世界坐标系中 `gripper0_grip_site` 的绝对位置，单位为米。角度由旋转矩阵按固定轴 XYZ 顺序计算，单位为度，满足 `R = Rz @ Ry @ Rx`。初始 `kb=0` 表示张开，`kb=1` 表示闭合。移动、旋转和拖动取实际到达的位姿，沿用开闭指令。纯开闭动作取动作前的位姿，仅改变 `kb`，避免把接触引起的被动位移当作目标。验收的 40 步不进入轨迹。这里的成功标记来自 CUA 回放，Pose 控制器的闭环成功率需要单独评测。

已有通过验证的标定回放也可以离线补导出。每个 `--replay` 指向包含 `data/` 和 `boundaries/validation.json` 的回放目录。输出目录必须是新目录。该命令检查回放证据并导出 Pose，跳过教师标注及 Qwen 分词审计。`--replay-only` 仍保留原有行为，在生成训练集前停止。

```bash
"$py" "$c/pose3d.py" --replay runs/check01/long00/replay --output runs/check01/pose3d
```

## 模型评测与 PEAR 环境

对已经部署的新版学生模型，在项目根目录使用新的评测输出目录。旧模式仍可选。不同接口的结果分目录保存。

```bash
python scripts/eval_pure_air_1000ep_pool.py init_queue --out-dir eval_semantic_01 --suites libero_goal --tasks 0 --trials 20
python scripts/eval_pure_air_1000ep_pool.py worker --mode semantic_click --out-dir eval_semantic_01 \
    --worker-id 0 --base-url http://127.0.0.1:18100/v1 --model qwen35-9b --model-label semantic_click
```

使用 PEAR 的 `WiggleLiberoEnv` 时，在驱动端和环境端都设置 `WIGGLE_HARNESS=semantic_click`、`WIGGLE_PLANNER_FORMAT_MODE=strict`、`WIGGLE_GROUNDING_MODE=frozen_grounder`、`WIGGLE_JOINT_GROUNDER=0`，并提供支持双图的 `WIGGLE_GROUNDER_URL` 和 `WIGGLE_GROUNDER_MODEL`。只支持固定相机。V2 的逐视角联合 RL 代理仍按两次独立请求计分，无法直接训练这个双图 Grounder。当前分支会拒绝这项混用。需要原样复现旧 V2 实验时，使用上文的基线提交。
