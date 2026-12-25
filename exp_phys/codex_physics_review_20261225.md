# Universal Throat 纯物理发声系统盲区诊断

**审查版本** `exp/pure-physics-route-a` · `551c76b` · 只读源码审查及现有 WAV 分析。

**核心判断：目前最大的突破口在三个地方。声道运动产生的非物理容积激励、女声高 F0 下的声门闭合动力学，以及优化器对真实周期波形缺乏约束。继续堆叠静态音色参数的收益已经很有限。**

以下全部建议遵守 `disable_cavity: true`。神经网络仅用于发声前运动控制及离线评价，发声与传播过程中不引入神经网络、噪声重生成或文本条件后处理。

## 一、最容易忽略的五个代码级物理盲区

### 1. ★★★★★ 亚基频轰鸣的首要嫌疑是运动声道的容积源

**这里发现了真正值得优先修复的物理离散问题。**

- `crates/chimera/src/anatomy/human.rs:1373–1417`，`resample()` 对每段取八点**调和平均面积**，即 \(A_H=8/\sum(1/A_i)\)。这适合计算声惯量。
- `crates/chimera/src/airway/network.rs:1750–1789` 却同时用这个面积计算声顺、容积和运动激励，`V=max(A,0.02)·dx`，`raw=−ΔV/Δt`。真实容积应当使用面积积分 \(V=\int A(x)dx\)。狭窄处移动时，调和平均面积可以剧烈变化，即使真实容积变化很小。
- `crates/chimera/src/airway/network.rs:512–515,1798–1809` 默认启用该源，经过两级 **60 Hz 低通**直接注入 `flow_sum`。`crates/chimera/src/voice/human_airway.rs:345–354,470–472` 开放声道仍保留 25%，遇到封闭恢复至 100%。这条路径正好覆盖异常低频。
- `crates/chimera/src/airway/network.rs:2004–2011,2045–2052,2237–2260`，`wallRadHpHz` 只过滤外辐射的 `wall_rad_sum`。运动容积源、壁面反向加载 `−uw`、唇口 `rad_direct` 和鼻孔辐射均绕过它。原本相消的分量被改变，还可能解释 +0.55 dB。
- **第二个隐藏缺陷**在 `crates/chimera/src/airway/network.rs:2211–2217,2237–2244`。唇口收缩时先执行 `ul_prev *= L_old/L_new`，输出却仍取 `p̄/L_new`。此时它已不等于实际的跨步 \(\Delta U_L/\Delta t\)，遗漏了惯量重映射项，可能产生单向低频脉冲。

**现有波形提供了额外证据。** 我对仓库里的女声 WAV 做了局部频谱检查，使用 48 kHz 原始波形、4096 点 Hann 窗。

| 样本与时刻 | B0 参数化声门 | 双质量声门 |
|---|---:|---:|
| `d_f01_conv` 2.069 s | 37 Hz | 36 Hz |
| `d_f01_conv` 2.688 s | 36 Hz | 35 Hz |
| `d_f01_conv` 0.213 s | 42 Hz | 41 Hz |
| `d_f03_stop` 2.645 s | 45 Hz | 44 Hz |

证据文件为 `exp_phys/runs/{B0_pure_fdtd,iter1a_twomass_def}/dev16/{d_f01_conv,d_f03_stop}.wav`。

更换整个声门模型后，低频事件仍在相同时间出现。**0–80 Hz 应首先排查两个模型共用的运动声道和气流路径。**

另外，`d_f01_conv.wav` 1.451 s 的谐波列为 144、287、429 Hz。80–150 Hz 中确实包含正常基频。`crates/chimera-cli/src/render.rs:523–526` 女声默认 168 Hz，`crates/chimera/src/phonetics/planner.rs:3253–3261,3645` 陈述句落调系数 0.79，规则目标可达 133 Hz。禁止盲目整体高通。

**置信边界**：运动容积计算存在明确物理问题，但各路径对 +15 dB 的贡献仍需独立消融定量，现有壁辐射实验不足以证明唯一来源。

### 2. ★★★★★ 声门仍以预设周期驱动，闭合回弹和湍流缺少统一动力学

- `crates/chimera/src/voice/human_voice.rs:1101,2343–2349` 默认使用 `ParametricGlottis`。`crates/chimera/src/sources/glottis.rs:343–345,664–698` 用相位积分、四片高斯求积、解析余弦和软圆角生成面积。已有纵向拉链闭合，但没有组织碰撞后储能释放形成的真实回弹。
- `crates/chimera/src/sources/glottis.rs:367–388,609–619,695–696` 已实现 48 ms 相关 jitter/shimmer/OQ 扰动。然而周期边界会更新振幅、后部缝隙和闭合参数，而 `post*y²` 在周期端点仍非零，导致跨周期面积存在跳变风险。
- **明确的时间尺度错误**：`crates/chimera/src/sources/glottis.rs:255,396–410,463` 的 `src_drift` 按 `fs/32` 初始化，却只在每个声门周期更新。结合 `crates/chimera/src/math.rs:245–257`，96 kHz 内部采样、200 Hz F0 时，设计的 0.5 Hz 漂移实际约为 **0.033 Hz**，而且漂移速度错误地随 F0 改变。
- `crates/chimera/src/airway/network.rs:2268–2324,2337–2379` 已有 Reynolds 门控和开放相吸气噪声，但本质仍是瞬时流速包络乘带限随机激励。缺少射流脱落、对流延迟、闭合涡旋残留及受耗散功率约束的湍流状态。
- `crates/chimera/src/sources/two_mass.rs:383–425` 已有非线性组织碰撞，但气动力只直接作用于下质量块，上质量块主要依赖弹簧耦合。声门内压力恢复和流动分离仍过简化。`crates/chimera/src/sources/valves.rs:36–57,159–193` 的唇簧和点击源也没有进入默认语音发声路径。

### 3. ★★★★★ 女声高 F0 存在多重闭合软化，感知优化容易破坏周期结构

这是我认为最可能解释女声 MPD 崩溃的机制。

| 机制 | 代码证据 | 物理后果 |
|---|---|---|
| 女性解剖与初始 OQ | `crates/chimera/src/anatomy/human.rs:287–289`，`voice/human_voice.rs:722–731,1738–1747` | 女声基础 OQ 约 0.678，男声约 0.552 |
| 高音额外开放 | `crates/chimera/src/sources/glottis.rs:541–553`，`voice/human_voice.rs:119` | 240 Hz 再增加约 0.149，280 Hz 增加约 0.229 |
| 闭合时间占比 | `crates/chimera/src/sources/glottis.rs:595–645` | 毫秒制拉链延迟与圆角转成相位后随 F0 增大，OQ 接近上限 |
| 女声额外漏气和扰动 | `crates/chimera/src/voice/human_voice.rs:1681–1693,1711–1725` | 后缝 0.05、相关扰动 1.0、压力耦合 0.55、低频吸气增益 0.28 |
| 多控制量联动 | `crates/chimera/src/voice/human_voice.rs:2667–2683,2705–2727` | 同一 `d_asp` 同时增加后缝、回程抖动及两种吸气增益 |

**结果是女声在高音、弱压、句尾等条件下更容易进入高 OQ 饱和区。** 闭合速度、最大流量下降率 MFDR、H1−H2、闭合相位及周期间一致性同时受到影响。女声谐波较稀，单根低次谐波的变化尤其显眼。

`exp_phys/perceptual_scorer.py:230–271` 的幅度谱和 WavLM 目标可以通过改变漏气量、频谱倾斜和共振峰带宽获得改善，却没有直接约束上述周期量。这能解释你观察到的 loss 下降 0.2116、MPD 从 −0.329 恶化至 −0.733 的方向。

**尚不能归因到某个具体优化参数。** 仓库 `exp_phys/runs/Track4_gan/report_v2.json:42–55,65–78` 只记录 B0 和 RouteA_Iter1，未包含你提供的最新最优参数及对应分数。

### 4. ★★★★☆ 一维声道在高频、鼻腔耦合和爆破瞬态上仍有结构性缺陷

- **横向模态缺失。** `crates/chimera/src/anatomy/human.rs:1222–1256` 把截面压缩成单一面积，侧音甚至使用面积下限表示。`crates/chimera/src/voice/human_airway.rs:1490–1523` 女声额外模态只有固定 1760/2950 Hz。4 kHz 以上缺少随口腔宽高、舌位变化的横向模态和左右侧通道干涉。
- **辐射阻抗过简。** `crates/chimera/src/airway/network.rs:2192–2245` 使用面积决定的固定并联 R–L 负载，无法区分同面积圆唇与扁唇的高频辐射及方向性。
- **软腭几何和声学端口脱节。** `crates/chimera/src/anatomy/human.rs:752–787,1306` 已限制软腭与舌体碰撞，但端口面积仍直接取 `a.velum*k²`。`crates/chimera/src/voice/human_airway.rs:441,1430–1435` 端口长度固定。更隐蔽的是 `airway/network.rs:1057–1074,1765–1779` 的挤压流分配只检查邻接节点面积，存在越过零开度端口注入的可能。
- **爆破仍依赖经验包络。** `crates/chimera/src/voice/human_airway.rs:1453–1462,1657–1665,1727–1740` 用面积阈值触发 18 ms 指数衰减和固定增益。缺少以闭塞腔储压、释放面积导数、射流动能为依据的瞬态能量计算。

### 5. ★★★★☆ 发声前大脑仍偏向逐音段目标，缺少跨器官轨迹最优化

- `crates/chimera/src/phonetics/planner.rs:1536–1550,1600–1633,1691–1707` 主要通过相邻元音距离、固定比例和特例实现协同发音。`4048–4089` 对短音段进一步裁剪坡道。
- `crates/chimera/src/control/score.rs:405–434` 对各器官目标独立加权平均，`crates/chimera/src/control/articulators.rs:126–163` 再分别执行二阶运动。目标正确仍可能因运动滞后而错过闭塞、释放或共振峰过渡。
- `crates/chimera/src/phonetics/conformer.rs:1859–1914,1919–1988,2130–2146` 已具备声门控制和三点元音样条，但默认 `a_son_art=0`，辅音动态控制覆盖有限。短句还受 `1441–1453` 的神经规划门限限制。

**下一个大脑应当学习连续的肌肉运动与跨器官时序，尤其是舌尖、舌体、软腭、声门外展、肺压之间的协调。**

## 二、Top 6 下一步升级，按预期听感收益与实施成本综合排序

| ROI | 升级 | 具体实现及验收 | 入口 |
|---|---|---|---|
| **1** | 双极粘热损耗完善 | 以现有 700 Hz、1.2 为起点，用正实导纳 \(Y(s)=\sum g_i s/(s+\omega_i)\) 拟合频变损耗，同时升级仍使用固定参考频率的串联粘阻。优先验证共振峰带宽和 MRD。 | `crates/chimera/src/airway/network.rs:599,1085–1123,1822–1828,2173–2185` |
| **2** | 修复运动容积与唇口辐射一致性 | 分离 \(L=\rho\int dx/A\) 与 \(C=\int A dx/(\rho c^2)\)，采用守恒重映射，单独核算移动辐射负载的动量变化。保留闭塞储压。 | `crates/chimera/src/anatomy/human.rs:1373–1417`、`airway/network.rs:1750–1809,2211–2244` |
| **3** | 女声专用闭合动力学 | 修复漂移时钟，联合约束实际闭合时长、OQ、MFDR 和后缝连续性。引入带阻尼的非线性接触回弹，避免仅靠圆角控制闭合。 | `crates/chimera/src/sources/glottis.rs:463–655`、`sources/two_mass.rs:398–425` |
| **4** | 相位相关射流与爆破 | 用局部压差、体积流量、开度变化及对流时间驱动涡能状态，注入功率受 \(\max(0,\Delta p\,U)\) 约束。避免重复叠加经验噪声源。 | `crates/chimera/src/airway/network.rs:2268–2379`、`voice/human_airway.rs:1444–1468,1657–1665` |
| **5** | 动态侧腔、软腭及高频模态 | 舌下腔随卷舌和口底运动，颊囊随颊压及下颌变化，喉室随室带收缩。加入截面驱动的少量横向模态和频变辐射阻抗。 | `crates/chimera/src/voice/human_airway.rs:422–457,1082–1105,1430–1443,1490–1523` |
| **6** | CHSM/CHCF 连续神经运动规划 | 发声前预测跨音节 B 样条控制点、肌肉刚度、闭塞与释放时刻、肺压和声带内收。训练时加入速度、加速度、jerk、接触和 VOT 约束，通过物理渲染离线评分。 | `crates/chimera/src/phonetics/conformer.rs:1859–1988`、`phonetics/planner.rs:1536–1550,2323–2353` |

### Track 1 实证应如何解读

- **粘热损耗是当前最强的低成本正向证据。** `exp_phys/runs/Track1_ablation/results.json:63–95,715–779`，loss 4.78046→4.76366，男声改善 0.03065，GAN −1.5089→−1.4151。说明修正声道内耗值得优先投入，但女声低频仍未改善。
- **侧腔值得动态建模，直接全局开启风险较大。** 同文件 `103–104,1185–1188,1293–1328`，男声颊囊降至 6/121，舌下腔最佳为 7/121。颊囊 0.18 同时令女声错误增至 16/124。其物理价值更可能来自构音相关的反共振。
- **喉室降低峰谷差不能单独说明自然度上升。** 同文件 `69,823–848`，p2v 降到 32.11 dB，但 loss 升至 4.79868。新增支路可能同时削弱重要谐波。
- **暂缓整体切换双质量声门。** `exp_phys/runs/iter1a_twomass_def/metrics.json:21–36,61–76` 相对 `B0_pure_fdtd/metrics.json:14–29,54–69`，女声 UTMOS 2.35→2.69，整体 WER 8.98%→11.02%。建议先移植碰撞动力学，并保留现有运动控制精度。

## 三、优化闭环最危险的五个盲区

### 1. 优化器的 stock 基线实际上已经改变了物理发声参数

**这是可以直接定位的配置缺陷。**

`exp_phys/opt_cmaes_surrogate.py:87,116–136,493–496` 将 `sheenScale` 的男女默认值设为 1.0/0.45。但 `crates/chimera/src/voice/human_voice.rs:114,1585,1682,1965–1966` 的真实值是 0.40/0.18，且 profile 直接覆盖。

**优化器 stock 的 sheen 增益为真实默认值的 2.5 倍。** 应先统一参数来源，保证空 profile 和 stock 向量等价，再解释 MPD 变化。

### 2. 13 频段归因只覆盖一个 MRD 子判别器

`exp_phys/gan_discriminator.py:656–698` 只计算 `model.mrds[2]` 的 log-magnitude 梯度，另一输入 `pow_mag` 被 detach，MPD 和其他两个 MRD 均未参与。每个频段按平均梯度归一化，也没有保留方向。

`exp_phys/runs/Track4_gan/report.json:68–97` 实际 80–800 Hz 合计为男声 **46.05%**、女声 **47.39%**。它是局部敏感度，不能直接解释为全模型失真贡献率。并且 `report_v2.json` 没有保存对应归因，现有结果无法独立确认使用了哪个 checkpoint。

建议增加双头分别归因、全部分辨率、带符号梯度及物理参数干预实验。

### 3. MPD 与 MRD 量纲失衡，简单平均会牺牲周期结构

`exp_phys/runs/Track4_gan/report_v2.json:2–8` 两头 gap 相差 **11.56 倍**。`exp_phys/gan_discriminator.py:129–140,226–230` 直接求和或平均，`exp_phys/opt_cmaes_surrogate.py:381–391` 再合入总目标。

建议按独立验证集对两头分别标准化，以 MPD、MRD、WER、感知损失做 Pareto 筛选，增加分性别和 F0 区间的退化约束。MPD 的 2/3/5/7/11 点重排也不能替代真实声门周期同步分析。

### 4. 感知损失正在追逐一个物理条件不同的参考

`exp_phys/perceptual_scorer.py:97,230–271` 使用 CHCV0008 输出作为参考。尤其值得注意的是 `crates/chimera/src/voice/human_voice.rs:1358–1391`，启用该参考链路还会改变女声后缝、闭合抖动、拉链宽度、回程圆角及吸气增益。

建议保留 B_ref 的内容和时序评价，同时增加真实录音分布约束，包括周期同步 H1*−H2*、H2−H4、CPP、分频 HNR、NAQ、MFDR、相位谱和 jitter/shimmer 联合分布。物理内部量直接从声门流与压力计算。

### 5. 高 AUROC 可能奖励录音域差异，WER 样本量又太小

`exp_phys/gan_discriminator.py:297–323,389–410` 已按说话人切分，但合成性别由说话人 ID 的 Python `hash()` 决定，验证只取中心裁片。`exp_phys/opt_cmaes_surrogate.py:482–484` 每性别仅八句，容易产生搜索过拟合。

建议匹配真实与合成的 F0、性别、响度、静音比例及录音带宽，增加跨说话人、跨语料、跨版本冻结判别器。最终采用独立留出集和双盲听测验收。

---

**我的第一轮实验建议**：固定同一运动轨迹、随机种子和声门配置，依次测量运动容积源贡献、唇口惯量重映射误差、声门漂移时钟修复。同步记录 \(U_g,\Delta p,-\dot V,U_{\rm lip},U_{\rm nose},U_{\rm wall}\) 的谱及互谱，直接定位低频能量来自哪里。

入口为 `crates/chimera/src/airway/network.rs:1674–2262` 和 `crates/chimera/src/voice/human_voice.rs:2320–2405`。这三项诊断建议优先于下一轮大规模参数搜索。当前没有修改仓库、启动训练或改变任何合成语义。