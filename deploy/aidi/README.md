# Wiggle2Click RL V2 · 8×B300 交接

本分支在 V1 夹爪重置执行器上实现 V2 训练策略。训练代码见 `wiggle2click/credit_v2.py`，PEAR 的增量补丁见 `deploy/aidi/package/pear-credit-v2.patch`。训练依赖集群提供的运行时、模型、Step 20 检查点和 Replay 数据。

## 在 Linux 开发机打包

从仓库根目录运行以下命令。

```bash
python3 deploy/aidi/prepare.py --check
bash -n deploy/aidi/package/resume20.sh
bash -n deploy/aidi/package/run.sh
python3 deploy/aidi/prepare.py /tmp/wiggle-v2-credit-upload
```

打包输出目录须为新目录。完整校验包含 Linux 环境的 `/usr/sbin/ss` 与 `/usr/lib64/libmnl.so.0`。源码校验可跨平台执行。

按 `deploy/aidi/cluster.env.example` 设置作业环境变量，或将可信的私有配置复制到上传目录下的 `cluster.env`。启动脚本会在作业中执行这个 shell 文件。私有配置不进入源码校验清单。将 `job.yaml.in` 复制到仓库外，填写项目、训练镜像、输出空间、绝对上传目录和新作业口令。以 `resume20.sh` 启动，脚本在作业本地恢复 PEAR，应用 V1 补丁并核对执行器，最后应用 V2 增量补丁。

- 从 V0 的 `global_step_20` 恢复模型、优化器和 extra，冻结参考模型为 SFT4500 E4。此入口专用于已备份的 Step 20 和 17 组预取提示。
- 先在 V1 执行器上跑固定 Val400，Step 21 清除旧 rollout 并重采这 17 组。之后沿用每 10 步保存、每 20 步验证，到 Step 300。保留 LR 3e-6、KL 0.002、严格格式、DAPO、每步 Replay 16 条与系数 0.01。
- 首先核对日志中的 `PEAR_CREDIT_V2_PATCH_OK=1`、`V2_GOAL_COUNTS`、`V2_PREDICATE_PROBE`、`V1_STEP20_VAL400_PASSED` 与 `V1_STEP21_PROMPTS_REQUEUED groups=17`。后两个标记来自原恢复逻辑。验证通过表示验证流程完整，未设置成功率阈值。

## 训练策略

所有开关由 resume20.sh 导出并传给 Ray。把四个布尔开关都设为 0 可恢复 V1 的采样和优势计算。环境成败、训练用二值 reward_score、验证及成功率口径保持不变。

| 变量 | 默认 | 作用 |
|---|---:|---|
| WIGGLE_V2_LENGTH | 1 | 同一 prompt 组内按轨迹统计 Planner 的有效 response token 数 L。每条轨迹的 Planner 优势乘以 clip(√(组均值/L), 0.75, 1.5)。排除 Grounder、padding 和零长度轨迹。 |
| WIGGLE_V2_FORMAT | 1 | 严格解析失败的可训练行取原优势、长度调整后优势和 −0.25 的最小值。不享受阶段减罚。 |
| WIGGLE_V2_STAGE | 1 | 只对有可靠多条件状态的失败轨迹降低已完成前段的负优势。 |
| WIGGLE_V2_PREFIX_SCALE | 0.30 | 已确认前段的负优势保留比例，范围 0 到 1。不会给失败动作正优势。 |
| WIGGLE_V2_PAIRS | 1 | Grounder 仍最多保留 12 行，按同一 pair_id 的两视角成对保留。保留首尾，在中间时间过密处淘汰整对，保留 top-k 和极线反馈。 |

训练时从 LIBERO 读取初始状态和每步后的最终目标条件。条件必须初始为假，首次变真后持续到结束，至少连续两个观测为真。多个条件符合时取最晚的首次达成轮。若在第 6 轮达成，后续一直保持但整个任务失败，则第 1–6 轮的负优势乘 0.30，第 7 轮起保持长度调整后的值。单条件、状态不可靠、终局不一致或轮次缺失均跳过阶段减罚。只传出训练用边界，目标状态不进入模型输入。该规则保护一段动作，不能识别其中每个动作的因果贡献。

按 [LIBERO 官方任务顺序](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/benchmark/libero_suite_task_map.py) 和 [BDDL](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/master/libero/libero/bddl_files)，Spatial、Object、Goal 均为单条件，Long 00–09 分别有 2、2、2、2、2、1、2、2、3、2 个条件。实际集群以启动输出为准。[Goal 03](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/bddl_files/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.bddl) 只检查碗在抽屉内，开抽屉本身不会触发减罚。

## 采证与判断

请回传 Step 21 起逐步原始 metrics、上述启动日志，以及 Step 20、40 的固定 Val400 文件和分任务计数。无需改训练代码。优先看以下 `training/v2/` 指标。

- `stage_partial`、`stage_scaled_rows` 和 `stage_removed_neg_share` 分别是识别到边界的轨迹数、应用减罚的行数、该步骤减掉的负优势绝对量占阶段调整前负优势绝对量的比例。跨步合并时累加 stage_removed_neg，再除以各步 after_neg 与 stage_removed_neg 的总和。
- `stage_unavailable` 包含缺失状态、无有效终局和轮次异常。若持续没有命中，先查 Long 的探针和具体任务条件。`pairs_missing`、`pairs_kept`、`pairs_after_prefix` 可检查定位采样是否真的覆盖后段。
- `before_neg_share` 和 `after_neg_share` 按有效 token 统计负优势绝对量占全部优势绝对量的比例。它们不能代替实际梯度或成功率。评估以同一固定验证集的 Long 及其他三个套件为准。同时启用多项修改时，验证集的总体变化无法单独归因于阶段减罚。

## 本地验证

```bash
python3 scripts/verify_credit_v2.py /path/to/Wiggle2Click_RL_Credit_Assignment_Evidence.zip
WIGGLE_TEST_PEAR_ROOT=/path/to/patched/pear python3 -m pytest -q tests/test_credit_v2.py tests/test_planner_format.py
```

快照验证需要可信的本地证据包和 PyTorch。验证脚本从包内读取已记录的 PEAR 文件，执行优势计算并逐 token 检查关闭 V2 时的数值一致性。历史记录没有逐轮任务条件和未保留的定位候选，相关机制由单元测试覆盖，实际效果需要集群验证。
