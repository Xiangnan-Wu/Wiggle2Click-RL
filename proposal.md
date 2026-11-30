# Research Proposal (ICML 2027)

## **Wiggle-to-Click: Collapsing Robot-Use into Computer-Use via Active Jacobian Probing**

> **一句话核心命题**：Computer-Use Agent (CUA) 之所以强大，是因为其观测空间与动作空间同为 2D 屏幕像素；Robot-Use Agent (RUA) 之所以脆弱且极其费算力，是因为它们强迫 VLM 凭空求解病态的 2D-to-3D 逆相机投影。我们证明：仅需 **0.4 秒主动微抖动（Active Micro-Probing）+ 在线 Broyden 雅可比更新**，即可在**零标定、零深度图、零 URDF、零训练**的条件下，将任意 4/6-DoF 机械臂（甚至绑上未知工具的机械臂）严格坍缩为一个 **2D Computer-Use GUI**——不仅让从未见过机器人数据的纯 GUI 模型零样本操控真机 Franka 并展现清晰的 **GUI-to-Robot Scaling Law**，更在 RL 后训练（GRPO）中作为动作空间比 PEAR 的 3D 位姿空间快 **10×–30×** 且具备零样本跨相机泛化能力。

---

## 1. 背景动机与文献定位

### 1.1 2026 年 Robot-Use Agent (RUA) 的核心僵局
2026 年下半年，Robot-Use Agent 成为具身智能最火热的新范式（代表工作包括 **PEAR**、**OpenRUA**、**AMP1**、**uni-robot-agent**、**HarnessVLA**、**X-Harness**、**WAA**），旨在利用通用大模型的语义推理与长程泛化能力替代高成本遥操驱动的专有 VLA。但现有工作全部陷入了**“3D 坐标鸿沟”**：

1. **零样本 RUA（uni-robot-agent, OpenRUA, AMP1）**：依赖精确的相机内外参标定、深度传感器、URDF/FK 与 3D 几何代码。一旦相机未标定、被碰歪、深度有噪点或末端加装未知工具，性能断崖式下跌；开源 VLM（如 Qwen/DeepSeek）在 3D 空间落地上的短板被成倍放大。
2. **原生 Sim-RL 推理模型（PEAR, EmbodyAgent）**：为了教会 Qwen-27B 从 2D RGB 图像直接输出 3D JSON 末端位姿，PEAR 消耗了 **~50,000 H100 GPU 小时**的稀疏任务 GRPO，本质上绝大部分算力都在用稀疏奖励暴力拟合“特定相机视角下的 2D→3D 几何投影”，既极其低效又天然绑定训练视角。
3. **重型 Agent Harness（HarnessVLA, WAA, X-Harness）**：通过堆叠记忆库、解析原语、想象预演 Agent 等复杂模块绕开 3D 落地难题，系统臃肿、对 Harness 设计高度敏感（RUIBench 表明接口设计可导致 40%+ 的成功率波动），缺乏统一的机器学习原语。

### 1.2 核心洞察：从“受 CUA 启发”到“数学坍缩为 CUA”
人类第一次使用一个**未知 DPI、甚至摆歪了 45° 的鼠标**时，不会去测量鼠标传感器的外参矩阵——我们只需**手腕轻轻晃一下（0.3 秒）**，观察屏幕光标的位移方向，瞬间建立局部映射，随后闭环点选目标即可。

本文将这一直觉形式化为极简的机器人交互接口 **Wiggle-to-Click**：
- **相比经典无标定视觉伺服（IBVS, Hosoda 1994 / Jägersand 1997）**：经典方法依赖人工贴标（AprilTag/特征点）与固定目标跟踪；我们将在线雅可比提升为**面向通用基础模型（CUA/VLM）的统一 Robot-Use Interface (RUI)**，新增四大 ML/几何核心机制：
  1. **Motion-Induced Self-Discovery（抖动即自发现）**：无需任何人工标记或 URDF，通过微抖动光流自动发现夹爪指尖或任意未知工具尖端；
  2. **Zero-Calib SVD Epipolar Verification（零标定极线幻觉拦截）**：利用 $4\times 3$ 探测雅可比的 1 维左零空间，在机器人**移动之前**零标定检测并拦截 VLM 的跨视角点击幻觉；
  3. **Optimal Probing Trade-off Theory**：给出像素追踪噪声 $\sigma_{\text{pix}}$ 与透视非线性曲率 $L$ 下的闭式最优探测步长 $\delta^* = \Theta(\sqrt{\sigma_{\text{pix}}/L})$ 及噪声点击下的局部收敛界；
  4. **双范式实证（Zero-Shot GUI Transfer + Click-Space RURL）**：首次跑通**纯 GUI 模型零样本控真机**并揭示 **GUI-to-Robot Scaling Law**；同时利用 8×H100 验证 Click-Space GRPO 全面超越 PEAR 式 3D-Pose GRPO。
- **相比 J-IDM (Li et al., 2026)**：J-IDM 需要大规模数据训练神经网络去预测逐像素雅可比场；我们**完全零训练**、0.4 秒在线实测雅可比，抗任意未见相机角度、中途相机撞击与未知工具改装。

---

## 2. 核心方法：Wiggle-to-Click

整体框架由 **4 个极简模块**组成（核心控制与几何代码 < 60 行，0 个可学习参数）：

```
[未标定多视角 RGB] ──(0.5s 微抖动)──▶ ① 光流自发现末端/工具点 + 初始雅可比 J_0
                                            │
[用户指令 + 带光标标记的双视角图] ──▶ ② 任意 CUA/VLM 输出 2D GUI 动作 (click/pinch/drag)
                                            │
                                    ③ SVD 局部极线一致性检验 (拦截跨视角幻觉)
                                            │
                                    ④ 置信度加权阻尼伺服 + Broyden 在线更新 + 残差自动重探
```

### 2.1 统一 2D GUI 动作空间（让 VLM 彻底告别 3D 坐标与欧拉角）
我们将归一化 `[0, 1000] × [0, 1000]` 像素坐标（直接对齐 Qwen-VL、UI-TARS、Claude CUA 原生预训练格式）作为唯一动作语言。输入给 VLM 的是**拼合的双视角图像**，并在当前追踪到的夹爪指尖/工具尖端位置渲染高对比度十字光标（让 VLM 像看双屏桌面鼠标一样直接感知当前末端位置）。

VLM 仅需输出以下 4 个原子 GUI 指令（JSON 格式）：
1. `click(view1=[u1, v1], view2=[u2, v2])`：将末端/工具尖端精准移动到双视角对应的 3D 空间点（3-DoF 到达、按按钮、预抓取悬停）。
2. `pinch(view1=[[uL1, vL1], [uR1, vR1]], view2=[[uL2, vL2], [uR2, vR2]], approach="top"|"direct")`：
   - **4-DoF 抓取（位置 + Yaw 旋转）**：VLM 直接点出物体两侧的两个夹爪接触点（如同触屏双指捏合），无需输出任何欧拉角！
   - **对称性消除**：由于 Franka 平行夹爪具有 180° 对称性，系统自动从 $\{(p_L \to p_L^*, p_R \to p_R^*),\; (p_L \to p_R^*, p_R \to p_L^*)\}$ 中选择角位移更小的配对，杜绝手腕多余翻转。
   - **视角无关的预抓取悬停（Camera-Agnostic Hover）**：若 `approach="top"`，系统利用探测雅可比的第 3 列 $\hat{j}_z = \partial u / \partial z$（即机器人世界坐标 $+z$ 在两个未标定画面中的精确投影方向！哪怕相机倒装或斜装 45° 也完全准确），先将目标像素沿 $+\hat{j}_z$ 偏移高度 $h$ 完成上方对齐，再垂直下探至目标点！
3. `drag(start_view1, start_view2, end_view1, end_view2)`：沿直线闭环拖拽（拉抽屉、推物体、擦桌面、拨杠杆）。
4. `gripper(state="open"|"close")`：开合夹爪（返回接触宽度/力矩状态作为文本反馈）。

*(6-DoF 扩展：用于倒水、侧抓、斜插等非垂直抓取任务时，额外追踪腕部参考点 $p_W$，在 `pinch` 中附加一个 2D 接近箭头 `approach_vec`，对应 6 次微抖动的 $12\times 6$ 雅可比。)*

---

### 2.2 抖动即自发现（Motion-Induced Self-Discovery）
如何在**不贴 AprilTag、不给 URDF、不跑大模型分割**的情况下，自动找到未标定画面里的夹爪指尖（或胶带绑上去的未知勺子尖端）？

利用物理因果律——**微抖动瞬间，画面中只有随指令运动的部分属于机器人本体/工具**：
- **情况 A（裸夹爪操作 —— 0.2s 夹爪微开合）**：保持臂关节静止，仅让夹爪开合 $\Delta g = \pm 2\text{cm}$。此时**整幅画面只有两根手指尖有非零光流**（大臂、小臂、手腕、背景光流严格为 0！）。对光流幅值图做简单的双峰聚类（2-means），直接锁定左右指尖像素 $p_L, p_R$ 及中心 $p_{\text{TCP}} = \frac{1}{2}(p_L + p_R)$。
- **情况 B（末端绑上未知刚性工具，如勺子/木棍 —— 0.2s 手腕微旋转）**：保持平移静止，令末端绕手腕做微小旋转 $\delta \omega$。由刚体速度公式 $\mathbf{v} = \omega \times \mathbf{r}$，**工具尖端具有最大的力臂 $|\mathbf{r}|$ 与像素光流速度**，取前景运动掩码中远离旋转中心的极值点即为工具尖端 $p_{\text{tool}}$！
- **在线连续追踪**：将自动发现的关键点直接喂给轻量实时点跟踪器 **CoTracker3**（或在线密集光流），以 30Hz 输出实时像素坐标 $u_t$ 及每点可见性置信度 $w_t \in [0, 1]$。

---

### 2.3 统一多视角雅可比探测（同时兼容双固定相机 & 固定+腕部相机）
设控制自由度为 $d$（3-DoF 平移 $d=3$；4-DoF 含 Yaw $d=4$；6-DoF $d=6$）。我们用统一误差向量 $e \in \mathbb{R}^{m}$ 覆盖两类主流机器人相机布局：

- **布局 A（双任意未标定固定 RGB 相机 —— 真机 Franka & WildCam 主打）**：
  - 两个视角均可观测末端关键点 $u = [u^{(1)}; u^{(2)}]$（例如 4-DoF 追踪两指尖时 $m = 8$），误差为：
    $$e = u - u^* \in \mathbb{R}^m$$
  - 两相机全局可见桌面，雅可比 $J = \frac{\partial u}{\partial x} \in \mathbb{R}^{m \times d}$ 从第 0 步起全局列满秩。
- **布局 B（1 第三人称 + 1 腕部相机 —— 零改动兼容标准 LIBERO / RoboDojo）**：
  - 第三人称追踪夹爪像素 $u_{\text{ee}}^{(1)}$，误差 $e_1 = u_{\text{ee}}^{(1)} - u_{\text{goal}}^{(1)}$；
  - 腕部相机中夹爪相对静止（固定像素 $u_{\text{ref}}^{(2)}$），移动机械臂等价于**目标物体在腕部画面中反向移动**，追踪目标像素 $u_{\text{obj}}^{(2)}$，误差 $e_2 = u_{\text{obj}}^{(2)} - u_{\text{ref}}^{(2)}$；
  - 联合误差 $e = [e_1; e_2] \in \mathbb{R}^4$。只要两相机光轴不共线，雅可比 $J = [\partial u_{\text{ee}}^{(1)}/\partial x;\; \partial u_{\text{obj}}^{(2)}/\partial x] \in \mathbb{R}^{4\times 3}$ 同样列满秩！当初始位置较远、目标尚未进入腕部视野时，自动置 $w_{\text{wrist}} = 0$，由第三人称先做粗逼近，目标一入镜腕部相机自动接管毫米级精对齐。

**微探测初始化（0.4~0.5 秒）**：机械臂在原地依次执行 $d$ 次正交微位移 $\Delta X = [\delta x_1, \dots, \delta x_d] \in \mathbb{R}^{d\times d}$（如平移 $\delta = 1.5\text{cm}$，偏航 $\delta_\psi = 10^\circ$），记录对应像素变化 $\Delta U = [\delta u_1, \dots, \delta u_d] \in \mathbb{R}^{m\times d}$，得初始局部雅可比：
$$\hat{J}_0 = \Delta U \cdot (\Delta X)^{-1}$$
*(注：采用对称中心差分 $+\delta/2, -\delta/2$ 可消去一阶截断偏置，且探测结束后机械臂恰好回到原点，零位置漂移！)*

---

### 2.4 零标定局部极线一致性检验（在移动前拦截 VLM 跨视角幻觉）
多视角 GUI 点击的最大隐患是：**VLM 在 View 1 点了红杯子，在 View 2 却误点了旁边的蓝杯子**（两条空间射线不相交！）。传统方法需要标定基础矩阵 $F$ 才能校验极线，而我们**免费从 $\hat{J}_0$ 里直接拿到局部极线约束**：

- 对 3-DoF 双视角雅可比 $\hat{J} \in \mathbb{R}^{4\times 3}$（列满秩 3）做奇异值分解，其唯一对应的零奇异值左奇异向量 $n \in \mathbb{R}^4$（$\|n\|=1,\; n^\top \hat{J} = 0$）张成了左零空间 $\text{Col}(\hat{J})^\perp$——几何上正是**未标定双相机的局部线性化极线约束**！
- 对任意 VLM 给出的目标点击误差 $e_0 = u^* - u_0 \in \mathbb{R}^4$，在机器人**移动 1 毫米之前**，立即计算正交投影残差：
  $$\epsilon_{\text{epi}} = \frac{|n^\top e_0|}{\|e_0\|}$$
- **若 $\epsilon_{\text{epi}} > \tau_{\text{epi}}$**（说明两个视角点到了不一致的 3D 位置），立即拦截该动作，并将 View 1 点击对应的极线（满足 $n_1^\top e_1 + n_2^\top e_2 = 0$ 的像素直线）直接画在 View 2 上反馈给 VLM 重新点击！
- 若存在微小像素误差（$\epsilon_{\text{epi}} \le \tau_{\text{epi}}$），后续阻尼最小二乘会自动将解投影到重投影误差最小的唯一 3D 中点。

---

### 2.5 鲁棒闭环伺服、安全 Broyden 更新与残差自动重探
收到通过校验的 GUI 目标 $u^*$ 后，底层以 5–10 Hz 运行闭环伺服直至 $\|e_k\| < \epsilon_{\text{tol}}$ 或达到最大步数/力矩接触阈值：

1. **可见性加权阻尼最小二乘（Weighted LM-IBVS）**：
   $$\Delta x_k = -\alpha \left(\hat{J}_k^\top W_k \hat{J}_k + \lambda_k I\right)^{-1} \hat{J}_k^\top W_k \, e_k, \qquad \Delta x_k \leftarrow \text{clip}(\Delta x_k, \Delta_{\max})$$
   其中 $W_k = \text{diag}(w_{k,i})$ 为 CoTracker 可见性权重（单视角遮挡自动降权），阻尼项 $\lambda_k = \lambda_0 + \gamma \|e_k\|$ 保证远处平滑直行、近处毫米级收敛。
2. **安全门控 Broyden 秩-1 在线更新**：
   执行 $\Delta x_k$ 并读出真实像素变化 $\Delta u_k = u_{k+1} - u_k$。**仅当无力矩碰撞且有效步长 $\|\Delta x_k\| > \delta_{\min}$ 时**更新雅可比（防止顶到桌面或微小噪声污染 $\hat{J}_k$）：
   $$\hat{J}_{k+1} = \hat{J}_k + \beta \frac{(\Delta u_k - \hat{J}_k \Delta x_k)\Delta x_k^\top}{\|\Delta x_k\|^2 + \epsilon}$$
3. **异常残差自动重探（抗“中途踢歪相机”）**：
   计算无碰撞自由空间下的归一化预测残差：
   $$\rho_k = \frac{\|\Delta u_k - \hat{J}_k \Delta x_k\|}{\|\hat{J}_k \Delta x_k\| + \eta}$$
   若连续两步 $\rho_k > \tau_{\text{reprobe}}$（例如实验中途有人把相机三脚架掰歪 30°），自动暂停 0.4 秒重新触发一次原地微探测，刷新 $\hat{J}_k$ 后无缝续跑！

### 2.6 核心算法伪代码（可直接落地实现）

```python
def wiggle_to_click_episode(robot, cams, vlm, instruction):
    # 1. Self-Discovery (0.2s gripper twitch) + Initial Probing (0.4s)
    kpts = self_discover_tips(robot, cams)          # optical flow during gripper twitch / wrist twist
    tracker = init_cotracker(cams.read(), kpts)
    J = active_micro_probe(robot, cams, tracker, delta=0.015)  # central-diff J in R^{m x d}

    for turn in range(MAX_VLM_TURNS):
        imgs = cams.read()
        u_curr, vis = tracker.update(imgs)
        # Render mouse-cursor overlay at current tracked tip(s)
        prompt_img = draw_cursor_overlay(imgs, u_curr)
        cmd = vlm.act(prompt_img, instruction, history)  # click / pinch / drag / gripper / done

        if cmd.type == "done": break
        if cmd.type == "gripper":
            robot.set_gripper(cmd.state)
            continue

        # 2. Zero-Calib SVD Epipolar Check BEFORE moving
        u_target = parse_gui_target(cmd, u_curr, J)     # handles 180-deg symmetry & hover offset via J[:, 2]
        if epipolar_residual(J, u_target - u_curr) > TAU_EPI:
            history.append(f"Cross-view click inconsistent; re-click along epipolar line.")
            continue

        # 3. Closed-Loop Weighted Damped Servo + Safeguarded Broyden
        reprobe_streak = 0
        for step in range(MAX_SERVO_STEPS):
            u_curr, vis = tracker.update(cams.read())
            e = u_curr - u_target
            if weighted_norm(e, vis) < PIXEL_TOL: break

            W = np.diag(vis)
            lam = LAM_0 + GAMMA * np.linalg.norm(e)
            dx = -ALPHA * np.linalg.solve(J.T @ W @ J + lam * np.eye(d), J.T @ W @ e)
            dx = clip_step(dx, MAX_STEP_NORM)

            contact = robot.move_cartesian_impedance(dx)  # compliant Franka controller
            u_next, vis_next = tracker.update(cams.read())
            du = u_next - u_curr

            if contact:
                history.append("Contact/force threshold reached.")
                break

            # Residual check for camera kick / severe nonlinearity
            rho = np.linalg.norm(du - J @ dx) / (np.linalg.norm(J @ dx) + 1e-3)
            reprobe_streak = reprobe_streak + 1 if rho > TAU_REPROBE else 0
            if reprobe_streak >= 2:
                J = active_micro_probe(robot, cams, tracker, delta=0.015)
                reprobe_streak = 0
            elif np.linalg.norm(dx) > DELTA_MIN:
                J = J + BETA * np.outer(du - J @ dx, dx) / (np.dot(dx, dx) + 1e-6)
```

---

## 3. 理论分析（ICML 严谨度保障，约 1 页）

这部分拒绝空洞堆砌，紧扣三个直接指导算法的物理-数学结论，且每条结论都能在仿真与 Franka 真机上做定量验证：

1. **Theorem 1（最优微探测幅度 $\delta^*$ 的噪声-曲率权衡）**：
   设透视投影映射 $f: \mathcal{X} \to \mathbb{R}^m$ 具有 $L$-Lipschitz 雅可比（即二阶透视曲率有界 $\|\nabla^2 f\| \le L$），点跟踪像素观测噪声方差为 $\sigma_{\text{pix}}^2$。则：
   - 单边有限差分探测的期望雅可比估计误差满足：
     $$\mathbb{E}\big[\|\hat{J}_0 - J(x_0)\|_F\big] \le c_1 \frac{\sigma_{\text{pix}}}{\delta} + c_2 L \delta$$
     极小化右侧得到闭式最优探测步长 $\delta^* = \Theta(\sqrt{\sigma_{\text{pix}} / L})$（中心差分可将二阶项压低至 $O(L_3 \delta^2)$，对应 $\delta^*_{\text{cent}} = \Theta((\sigma_{\text{pix}}/L_3)^{1/3})$）。
   - **实证呼应**：在真机 Franka 上扫描 $\delta \in \{0.3, 0.7, 1.5, 3.0, 5.0\}\text{cm}$，绘制 U 型误差曲线，实测谷底与理论 $\delta^*$ 高度吻合！

2. **Theorem 2（含 VLM 点击噪声的阻尼 Broyden 局部收敛界）**：
   设 VLM 像素点击噪声为 $\|\epsilon_{\text{click}}\| \le \varepsilon$，真实雅可比最小奇异值 $\sigma_{\min}(J^*) \ge \mu > 0$。当初始探测误差满足 $\|\hat{J}_0 - J(x_0)\| \le \kappa \mu$ 且步长位于收敛半径 $r_0$ 内时，带阻尼的 Broyden 闭环迭代收敛到 3D 终态误差球：
   $$\limsup_{k \to \infty} \|x_k - x^*\| \le \frac{\varepsilon}{\mu} + O(\sigma_{\text{pix}}/\mu)$$
   揭示了一个直观推论：**增加非共线视角或增大视角夹角直接增大最小奇异值 $\mu$，从而按 $1/\mu$ 比例线性压低 VLM 点击噪声带来的 3D 误差**。

3. **Proposition 3（局部极线幻觉检验的完备性界）**：
   对 $4\times 3$ 探测雅可比 $\hat{J}_0$ 的左零向量 $n$，任意真实 3D 目标满足 $|n^\top (f(x^*) - f(x_0))| \le \frac{1}{2} L \|x^* - x_0\|^2 + \|\hat{J}_0 - J(x_0)\| \|x^* - x_0\|$，由此给出误拒率与幻觉召回率可控的解析阈值 $\tau_{\text{epi}}$。

---

## 4. Section 5 范式延伸（充分发挥 8×H100）：Click-Space RURL vs. 3D-Pose RURL

为了给 ICML 提供不可辩驳的 **Machine Learning 训练/表征贡献**，我们利用 **8×H100** 做一组极其干净的对照 RL 实验：

- **科学假设**：PEAR 之所以需要 50,000 H100 小时，是因为它在让 VLM 用稀疏奖励去学一个**依赖相机外参的 3D 映射**；将动作空间换为 **Wiggle-to-Click 2D 像素原语**后，VLM 只需学“操作策略与时序决策”，无需从头学 3D 投影。
- **严格控制变量的实验设置**：
  - **基座模型**：开源 VLM（如 `Qwen2.5-VL-7B` 或 `Qwen3-VL-8B`）+ LoRA；
  - **RL 算法**：完全相同的多轮 GRPO（基于 `verl` / `OpenRLHF` + vLLM 异步 rollout），纯任务二值成功奖励；
  - **环境**：并行仿真（LIBERO-Pro MuJoCo 多进程 + ManiSkill3 GPU 并行）；
  - **对照组（唯一变量 = 动作空间）**：
    1. **3D-Pose GRPO（PEAR 范式）**：输出 `<think>...</think>` + 3D 末端位姿 JSON；
    2. **Click-Space GRPO（Ours）**：输出 `<think>...</think>` + `click/pinch/drag` 2D 像素 JSON，由 Wiggle-to-Click 闭环执行；
  - **算力预算**：单机 **8×H100 跑 24–48 小时（192–384 GPU 小时）**。
- **杀手级评测**：
  1. **样本效率曲线**：同等 GPU 小时下，Click-Space GRPO 的收敛速度与最终成功率碾压 3D-Pose GRPO；
  2. **跨相机零样本泛化（核心炸点）**：直接把训练好的两个 Checkpoint 放到**全新未见相机机位（旋转 30°–90°，零标定）**及**真机 Franka**上零样本测试——3D-Pose GRPO 崩盘，Click-Space GRPO 几乎无损迁移！

---

## 5. 全面实验设计（仿真 + Franka 真机）

### 5.1 仿真基准与对比基线
| 评测套件 | 具体任务 | 核心验证目标 |
| :--- | :--- | :--- |
| **LIBERO & LIBERO-Pro** (MuJoCo) | Spatial / Object / Goal / Long + OOD Pro 扰动 | 与 **PEAR**、**OpenRUA**、**$\pi_0$**、**OpenVLA**、**uni-robot-agent** 直接公平对标（验证 Config B 固定+腕部 & Config A 双固定视角）。 |
| **ManiSkill3** (或 **RoboDojo**) | 含旋转插入、抽屉/柜门、双物体精密装配等 10–15 个任务 | 验证 4-DoF `pinch` / 6-DoF 扩展、大规模 8×H100 RL 训练与复杂接触任务。 |
| **`WildCam` 极端无标定压力测试** *(自建协议，1 天可搭)* | ① **Zero-Calib Random View**（每局随机未见相机角度+FOV）；<br>② **Mid-Episode Camera Kick**（执行至 50% 时相机突转 15°/30°/45°）；<br>③ **Unknown Tool Extension**（末端随机挂载未知长度/弯角延长杆）。 | 直接击穿所有依赖相机标定、URDF 或固定视觉分布的 RUA 与 VLA。 |

**核心对比基线**：
- **专有 VLA**：$\pi_0$ / $\pi_{0.5}$、OpenVLA；
- **3D 坐标 / 代码 RUA**：**uni-robot-agent**（3D 标定接口）、**OpenRUA**、**PEAR**（引用/复现 3D-Pose 范式）；
- **视觉辅助/包裹 VLA**：**HarnessVLA**、**MOKA / PIVOT**（纯视觉标注选点无在线雅可比）。

### 5.2 GUI-to-Robot Scaling Law 实验（发挥 8×H100 批量推理优势）
用同一套零训练 Wiggle-to-Click 接口，批量评测 **6–8 个不同量级与家族的模型**：
- **纯 GUI / Computer-Use 模型**（0 机器人数据）：UI-TARS-7B / 72B、OS-Atlas、Qwen2.5-VL / Qwen3-VL 系列；
- **前沿闭源多模态 / CUA 模型**：Claude (Computer-Use)、GPT 系列、Gemini 系列。
- **绘图**：横轴为各模型在纯 GUI 基准（**ScreenSpot-Pro**）的得分，纵轴为在 LIBERO-Pro / WildCam 上的零样本操控成功率，计算 Pearson $r$ 与拟合斜率！

### 5.3 Franka Panda 真机实验方案
- **底层安全硬件栈**：Franka Panda + `deoxys` / `polymetis` / `franka_ros` 运行 **低刚度笛卡尔阻抗控制（Cartesian Impedance Control）** + 单步最大位移限幅（3–4 cm）+ 末端外力超阈自动软停（作为接触信号回传给 VLM）。
- **相机极简配置**：两台普通廉价 RGB 摄像头（如 Logitech / RealSense 只取 RGB 关掉深度），随便架在桌面两侧三脚架上，**全程禁止任何手眼标定（Hand-Eye Calibration）**。
- **8–10 个真机任务（每任务 10–15 次试验）**：
  1. 杂乱桌面 OOD 抓取与分类放置（测语义+遮挡鲁棒性）；
  2. 抽屉拉开 & 关上（测 `drag` 闭环拖拽）；
  3. 按钮按压 / 拨动开关（测毫米级 3D 到达精度）；
  4. 竖立笔/块特定角度旋转抓取与叠杯（测 4-DoF `pinch`）；
  5. 6-DoF 倾倒/斜插（测 6-DoF 扩展）；
  6. **🔥 杀手 Demo 1 — Live Camera-Kick**：抓取进行到一半，真人入镜把三脚架硬生生掰歪 30°~45° $\to$ 预测残差超阈 $\to$ Franka 暂停 0.4 秒原地微抖动 $\to$ 无缝完成抓取！（对比：标定 RUA 和 $\pi_0$ 直接抓飞或撞桌）；
  7. **🔥 杀手 Demo 2 — Taped-Spoon Unknown Tool-Use**：用胶带在 Franka 夹爪上斜着绑一把未知长度的勺子/木尺，零 URDF 更新、零标定，通过手腕微旋转自发现勺尖 $\to$ 用勺尖精准拨/推/舀目标物体！
  8. **🔥 杀手 Demo 3 — Sim-Trained Click-Space GRPO 零样本真机迁移**：直接加载 8×H100 仿真训出的 Click-Space GRPO 7B 模型，不微调、不标定，直接操控真机 Franka！

### 5.4 必备核心消融实验（Ablation Table）
1. **去掉 Broyden 在线更新**（仅用初始固定 $\hat{J}_0$） $\to$ 证明大范围运动下的透视非线性误差累积；
2. **去掉 SVD 极线检验（$P_\perp e_0$）** $\to$ 统计 VLM 跨视角点击幻觉导致的失败率下降幅度；
3. **去掉残差自动重探** $\to$ 证明在 Camera-Kick 下的恢复能力；
4. **去掉可见性权重 $W_k$** $\to$ 证明单视角遮挡时的鲁棒性；
5. **探测步长 $\delta$ 扫描（0.3cm ~ 5cm）** $\to$ 验证 Theorem 1 的 U 型误差曲线；
6. **探测方式对比**：手眼标定（Oracle）vs. Wiggle-to-Click（零标定，0.4s） $\to$ 证明 0.4 秒在线探测几乎无损追平精确手眼标定，并在扰动下全面反超！

---

## 6. 审稿人攻击预演（Pre-Mortem & 防御策略）

| 审稿人潜在尖锐质疑 | 提前准备的致命反击 |
| :--- | :--- |
| **Q1: “Broyden 无标定 IBVS 90年代就有了，核心算法新意不够！”** | 明确区分：(1) 我们不是重复视觉伺服控制律，而是解决 2026 RUA 领域最痛的 **Action-Interface 瓶颈**——首次将现代 **Computer-Use Foundation Models 零样本无缝映射到物理机器人**；(2) 我们提出面向 VLM/CUA 的三个全新机制：**Motion-Induced Self-Discovery**、**SVD 零标定跨视角幻觉拦截**、**Click-Space RURL 范式**，以及完整的 **GUI-to-Robot Scaling Law** 与 **最优探测理论**。 |
| **Q2: “微抖动会不会撞到旁边的物体？或者高频动态任务太慢？”** | (1) 初始微抖动在安全的初始自由空间进行，幅度仅 1.5cm（且可配合 Franka 柔顺阻抗，极低碰撞力）；(2) 正常任务全程仅开局抖 1 次（0.4s），后续全是每步免费的 Broyden 更新，几乎零时间开销；(3) 坦诚说明超高速动态拦截（如接飞球）属于未来与高速伺服结合的方向，但在桌面/长程/接触操作中 5–10Hz 闭环完全游刃有余。 |
| **Q3: “如果点跟踪器（CoTracker）在严重遮挡或快速旋转时跟丢了怎么办？”** | (1) 双视角互补 + 可见性加权 $W_k$（单视角丢点不影响另一视角）；(2) 每轮 VLM 决策间隙如果双视角置信度均跌破阈值，只需 0.2s 夹爪微开合光流即可**零漂移重定位**关键点！ |
| **Q4: “相比纯单目方法，你需要 2 个相机，算不算强假设？”** | 几乎所有现代机器人平台与主流基准（LIBERO, RoboDojo, Franka, ALOHA）**标配至少 2 个相机**（双固定或固定+腕部）；且我们相比现有方法**省掉了昂贵的深度相机、手眼标定板、外参维护和 URDF**，硬件部署门槛实际上低了一个数量级！ |

---

## 7. 8 周落地执行排期（面向 ICML 2027 截稿）

假设目标为 **ICML 2027（通常 2027 年 1 月底截稿）**，从 **2026 年 12 月初**算起刚好 **8 周黄金窗口**，节奏非常紧凑且完全可执行：

| 时间 | 核心里程碑 | 交付产出 |
| :--- | :--- | :--- |
| **Week 1** | **仿真 MVP 跑通** | 在 LIBERO (MuJoCo) 上实现 `Wiggle-to-Click` 核心库（光流自发现 + CoTracker3 + 4-DoF Broyden + SVD 极线检验），零外参跑通前 10 个任务 + Camera-Kick 测试。 |
| **Week 2** | **Franka 真机首飞 + U 型曲线验证** | 接入 Franka 笛卡尔阻抗控制 + 两台未标定 USB 相机；跑通 `click`/`pinch`/`drag`；实测 Theorem 1 的探测步长 U 型曲线；录出 **Camera-Kick** 和 **Taped-Spoon** 初版视频。 |
| **Week 3** | **全量仿真评测 & Scaling Law** | 8×H100 并行跑完 **6–8 个纯 CUA/开源 VLM 模型** 在 LIBERO-Pro + ManiSkill3 + `WildCam` 的全量评测与消融，画出 **GUI-to-Robot Scaling Law** 主图。 |
| **Week 4–5** | **8×H100 Click-Space GRPO 实验** | 搭建 Qwen-VL-7B/8B + LoRA GRPO 训练流，跑完 **Click-Space GRPO vs. 3D-Pose GRPO (PEAR 范式)** 对比 + 跨视角零样本泛化 + 真机 Franka 零样本迁移评测。 |
| **Week 6** | **全量真机实验 + 6-DoF 扩展** | 跑完 8–10 个真机任务 × 10–15 次重复的严格统计表（对比 $\pi_0$/OpenVLA/标定 RUA），补齐 6-DoF 倾倒/斜插实验并拍摄高清项目主页 Demo。 |
| **Week 7** | **理论打磨 + 论文全稿与精美配图** | 补全 Theorem 1–2 & Proposition 3 完整证明（Appendix）；绘制高颜值 Figure 1 Teaser、方法架构图、Scaling Law 与 U 型理论对照图。 |
| **Week 8** | **内部模拟审稿 + 补强实验 + 润色投稿** | 针对薄弱消融做最后补点，反复精简文字突出“Simple & Effective”的 ICML 风格，定稿提交！ |

---

## 8. 建议的论文目录骨架与核心图表清单

- **Figure 1 (Teaser)**：左：传统 RUA 的 3D 坐标鸿沟与标定崩塌；中：Wiggle-to-Click 0.4s 微抖动将任意未标定机械臂/未知工具变成 2D 鼠标界面；右：三条炸裂结果缩略图（GUI-to-Robot Scaling Law、中途掰歪相机自动恢复、Click-Space GRPO 20× 加速）。
- **Figure 2 (Method Overview)**：自发现 $\to$ 微探测 $\to$ SVD 极线校验 $\to$ 加权 Broyden 闭环伺服的极简一图流。
- **Figure 3 (GUI-to-Robot Scaling Law)**：纯 GUI 模型 ScreenSpot-Pro 分数 vs. 零样本机器人操控成功率强正相关曲线。
- **Figure 4 (Theory Meets Real Franka)**：Theorem 1 理论预测曲线 vs. 真机 Franka 实测探测步长 $\delta$ 的 U 型误差曲线。
- **Figure 5 (Click-Space vs. 3D-Pose GRPO on 8×H100)**：训练曲线（GPU 小时 vs 成功率）+ 未见相机视角泛化柱状图。
- **Table 1 / 2 / 3**：LIBERO-Pro & ManiSkill3 主表、`WildCam` 极端扰动表、Franka 真机定量表 + 完整消融表。
