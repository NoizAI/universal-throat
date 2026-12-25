# Universal Throat 路线 A 源码级深度审计

**审计基线** `1bb19e261d8d3c89af4535e3e41a2e733bc67642`，已核实 HEAD，受版本控制的工作区无未提交修改。七个指定文件共 10,338 行，并沿调用链核对了直接相关的声门、声学网络、Conformer、评分器、实验配置和历史结果。

**审计方式** 全程只读。未修改源码、运行训练、重新渲染或重新评测 held16。下文区分源码事实、由源码计算得到的数值、已有实验结果及尚待验证的因果假设。引用使用实际文件名和当前 HEAD 行号。

**核心结论**

| 优先级 | 发现 | 证据 |
|---|---|---|
| P0 | 优化器当前确实关闭了 CHCV 波形处理，但普通 CLI 和 daemon 默认入口没有强制路线 A，错误传参可重新启用神经声学后处理 | `render.rs:710–715,813–815,1474–1477,1563–1579` |
| P0 | GAN V4 的说话人隔离断言不能发现跨域同人泄漏，验证又固定截取前 80 条，按默认数据排列会遗漏整个第二验证域 | `prepare_gan_v4_data.py:202,344–359`，`gan_discriminator.py:449–457` |
| P1 | 56D 实际由 **42 个 profile 参数和 14 个 V2 参数**组成，105 个物理槽中有 **63 个未搜索** | `profile.rs:116–239`，`opt_cmaes_surrogate.py:41–115` |
| P1 | 女声除已知三项外，还存在独立的声门几何、声源闭合、扰动、句尾压力、齿擦音和传播滤波分支 | `human_voice.rs:1660–1788,2491–2768`，`human_airway.rs:688–726,1679–1749` |
| P1 | Iter3 女声的实际传播参数产生约 **−3.57 dB 高频搁架、−4.02 dB 中频峰值增益、+5.82 dB 低频搁架**，并叠加固定 13.5 kHz 低通 | `human_voice.rs:343–347,552–594`，`route_a_iter3_v3ssl.json:132–134,154–157` |
| P1 | 现有 GAN 和主感知目标无法直接观察 12–16 kHz，SFM 也没有直接进入优化目标 | `gan_discriminator.py:41–45`，`perceptual_scorer.py:36–39,276–282` |
| P1 | 判别器重新微调后沿用了旧判别器的 MPD 门槛，代理模型也没有学习该门槛 | `opt_cmaes_surrogate.py:214–220,262–274,691–693,753–803` |

---

## 一、P0/P1 代码缺陷与隐蔽 Bug

### 1.1 路线 A 红线审计

**结论：当前优化脚本的标准 daemon 路径符合发声及发声后纯物理要求。整个 CLI 系统尚未形成强制性的路线 A 安全边界。**

| 路径 | 实际行为 | 判定 |
|---|---|---|
| CMA-ES 候选渲染 | 请求顶层明确传入 `disable_cavity=True` | 通过。`opt_cmaes_surrogate.py:304–315` |
| 对抗刷新 hard fake | 同样明确关闭 cavity | 通过。`opt_cmaes_surrogate.py:486–499` |
| GAN 旧数据生成 | 明确关闭 cavity | 通过。`gan_discriminator.py:519–555` |
| GAN V4 数据生成 | 明确关闭 cavity | 通过。`prepare_gan_v4_data.py:265–300` |
| daemon 的标准路线 A 请求 | 每个任务新建 voice，跳过权重绑定，最终没有 cavity 实例可执行 | 通过。`render.rs:1550–1581`，`human_voice.rs:359–360,529–536` |
| `render text` | 默认没有 Conformer，但对英语仍调用 `set_cavity_weights(None)`，触发物理参数重置 | 有隐藏差异。`render.rs:646–669,710–715,1868` |
| `render texts --conformer` | 英语 spoken 默认绑定模型内的 cavity，随后允许整句非因果处理 | **不满足路线 A**。`render.rs:710–715,795–815,834,958–965` |
| daemon 缺少或错误传入 `disable_cavity` | 默认解析成 `false`，且仅识别请求顶层布尔值 | **P0 接口风险**。`render.rs:1474–1477,1563–1567` |

#### P0-01　`disable_cavity` 采用默认开放策略

当前逻辑是：

```text
use_cavity =
    (english_speech || enable_cavity || cjk_ready)
    && spoken_voice
    && !disable_cavity
    && (cavity_lang == 0 || cjk_ready)
```

`render.rs:1561–1567`。

因此以下情况均不能保证关闭 CHCV：

- 把 `disable_cavity` 放进每个 job。
- 使用字符串 `"true"` 或数值 `1`。
- 只设置 `no_cavity_spans=true`。
- 误以为 `render texts` 支持相同的关闭协议。

解析和使用位置分别见 `render.rs:1472–1478,1493–1504,1563–1578,1723–1742`。

**建议** 建立独立路线 A 入口，强制要求顶层布尔值 `disable_cavity=true`，拒绝冲突参数，在调用非因果处理前检查路线属性。保持现有离线参考音频生成能力与路线 A 的执行入口隔离。

#### P0-02　实际加载的模型确实包含 CHCV0008

`ChimeraDaemon` 默认附带 `--conformer` 和 `--semantic`，输出采样率为 48 kHz。见 `eval_harness.py:41–45,182–202`。

我按解析器定义只读检查了仓库中的 `web/public/data/prosody-en.chcf.gz` 前缀和内嵌块头，结果如下。

| 项目 | 核验结果 |
|---|---|
| 外层格式 | `CHCF0002` |
| `flags` | `0x7f` |
| `head_src` | 存在 |
| 内嵌 cavity | `CHCV0008` |
| 内嵌块声明长度 | 42,416,308 字节 |

解析规则见 `conformer.rs:332–449,545–586`。CLI 使用的是完整 `from_bytes`，见 `render.rs:90–100`。

这说明**加载权重和执行权重必须分开审计**。当前 `disable_cavity=true` 阻断了绑定，但进程启动仍解析内嵌声学模型。

已有 `ConformerModel::from_bytes_without_cavity()` 和 `from_bytes_split()` 可作为专用纯物理入口的实现基础，避免不必要的声学权重构建，见 `conformer.rs:460–474`。这是可以直接复用的既有能力。

#### P0-03　GPU 分阶段接口的关闭检查不完整

`chcv8_gpu_stage1` 检查 `cavity_enabled`，stage2 和 stage3 只检查 cavity 对象是否存在。外层 HumanVoice 也只检查 `spoken`。

见 `human_voice.rs:392–402,1344–1364`，下游见 `cavity.rs:1121–1157`。

如果调用方已经取得 session，随后关闭 cavity，后两阶段仍缺少同等检查。**当前优化 daemon 不调用这三个接口**，因此这是共享 API 的潜在红线缺口。

---

### 1.2 完整参数覆盖顺序

源码实际方法名为 `apply_voice_profile()`。`apply_source()` 在初始化、setter、profile 和 V2 过程中会被调用多次，并不存在每个 `render()` 开头统一重置全部参数的行为。

#### A. 普通 `render text / texts`

| 顺序 | 执行位置 | 写入内容与覆盖关系 |
|---|---|---|
| 1 | `render.rs:680–688` | 先合成情绪 profile，再决定 `profile.base > body_mix`。计划基频取 `align.f0_hz > profile.f0_hz > body 默认值` |
| 2 | `render.rs:704–708` | `spoken_voice` 显式覆盖 `english_speech`，新建 HumanVoice，安装 spoken 默认集 |
| 3 | `render.rs:479–514,709` | `CHIMERA_SPEECH_STYLE` 写 F0、压力、张力、气声、亮度、粗糙度、噪声、损耗和会厌设置 |
| 4 | `render.rs:710–713` | 英语且开启 spoken 时调用 `set_cavity_weights()`，**即使权重是 None** |
| 5 | `human_voice.rs:1308–1313,1372–1405` | cavity 同步函数重新写入部分声源、传播和 zipper 参数 |
| 6 | `render.rs:714–715`，`human_voice.rs:1879–2164` | profile 再覆盖物理参数，调用 `apply_source()`，必要时重新计算及 snap 声道 |
| 7 | `render.rs:725–739` | `seg_durs` 仅在长度精确匹配时应用 |
| 8 | `render.rs:740–771` | 组装计划参数，显式 align 优先于 profile 部分字段，最后 `speech_style()` 可再次覆盖 |
| 9 | `render.rs:773–794` | 外部 override 或 Conformer → 情绪韵律 → 显式 F0 track |
| 10 | `render.rs:795–807` | 安装 cavity spans、情绪条件、gestures、`src_spans` |
| 11 | `render.rs:808–815` | 计算尾长和延迟，分块渲染，允许整句 CHCV0008 替换输出 |

**关键差异** 普通路径没有调用 `set_v2_tuning()`，没有解析每个 job 的 `v2` 和 `two_mass`。在普通 CLI 下直接传入优化器的最佳配置，不能复现完整 56D 引擎状态。见 `render.rs:822–965,1583–1606`。

#### B. `render daemon` 的 plan 阶段

| 顺序 | 执行位置 | 行为 |
|---|---|---|
| 1 | `render.rs:1214–1228` | 解析线程、16–96 kHz 输出率及 oversampling，加载 G2P、Conformer、CJK 模型，建立计划缓存 |
| 2 | `render.rs:1041–1059` | 读取 id、文本、body 和 align，计算基频与环境变量 F0 倍率 |
| 3 | `render.rs:1062–1119` | 特定中文、日文输入走独立神经运动规划路径，可能替换 body 和默认 profile |
| 4 | `render.rs:1123–1157` | 常规路径解析 phrases，必要时执行英语神经前端细化，再处理音段时长 |
| 5 | `render.rs:1158–1176` | 根据固定默认值、align 和 speech style 生成基础 plan |
| 6 | `render.rs:1177–1187` | 外部 override 或 Conformer，之后叠加显式 F0 track |
| 7 | `render.rs:1190–1202,1438–1445` | 按字符串 id 保存 CachedPlan，重复 id 直接替换 |

#### C. `render daemon` 的 render 阶段

| 顺序 | 执行位置 | 实际覆盖关系 |
|---|---|---|
| 1 | `render.rs:1472–1478` | 读取请求级 `disable_cavity`、`enable_cavity`、语言、spans、float 和 meta |
| 2 | `render.rs:1493–1519` | 读取缓存计划；job 的 profile 文件或对象**整体替代**缓存默认 profile |
| 3 | `render.rs:1520–1548` | job 情绪优先于缓存情绪，合成 profile；`profile.base` 优先于缓存 body；声源基频优先采用 profile |
| 4 | `render.rs:1549–1552` | 从缓存决定 spoken，创建全新 HumanVoice，关闭 telemetry，安装 spoken 默认集 |
| 5 | `render.rs:1553–1556` | 运行 `voice_style()`，可能覆盖声源和声道设置 |
| 6 | `render.rs:1557–1579` | 计算是否允许 cavity，允许时依次设置语言、LoRA、专用权重、主权重；路线 A 跳过整段 |
| 7 | `render.rs:1580–1582` | `apply_voice_profile()`，应用物理参数 |
| 8 | `render.rs:1583–1587` | 解析并调用 `set_v2_tuning()`，**反序列化失败时静默跳过整个 V2** |
| 9 | `render.rs:1588–1607` | 处理可选 two-mass 引擎，能替代默认声门发生器 |
| 10 | `render.rs:1609–1646` | 解析韵律、override、post_override，决定是否重规划 |
| 11 | `render.rs:1647–1691` | 英语重规划时重新解析基频、语速、重音、元音、呼吸及控制参数 |
| 12 | `render.rs:1692–1719` | job override 或缓存 override 或 Conformer → 情绪 → post_override → 缓存 F0 track；否则复用旧计划 |
| 13 | `render.rs:1720–1745` | 创建可选 cavity 元数据，安装 gestures 和 `src_spans` |
| 14 | `render.rs:1746–1755` | 按计划长度渲染，调用可选非因果处理，写 WAV |
| 15 | `render.rs:1757–1789` | 写入可选 `cavmeta.json` 和音素文件 |

#### D. HumanVoice 内部的最终写入顺序

| 阶段 | 最终行为 | 证据 |
|---|---|---|
| 构造 | `DEFAULT_SOURCE`，初始 F0 110，物理声道、固定传播器、增益、首次 `apply_source()` | `human_voice.rs:55,1101–1202` |
| spoken | 重建噪声、壁面、声门、传播、zipper、默认 OQ 和源参数 | `human_voice.rs:1612–1808` |
| 间接调用 | `set_chink_scale`、`set_open_quotient_offset`、`set_source` 分别调用 `apply_source()` | `human_voice.rs:1221–1245,1772–1783` |
| profile | 声道 → 壁面 → articulation → 源 → 噪声 → zipper → fold → propagation → `apply_source` | `human_voice.rs:1883–2163` |
| V2 | 写入控制参数、传播器、热损耗、器官及附加物理模块，最后调用 `apply_source()` | `human_voice.rs:1485–1516` |
| 分块 | CLI 每 128 个输出样本调用 `render()` | `render.rs:42–45` |
| 控制率 | 每 `64*m` 个内部样本执行一次 `control()`，即每 64 个输出样本；48 kHz 下约 1.333 ms | `human_voice.rs:1120–1121,2365–2370,2448–2455,2505–2506` |
| 每个控制周期 | 重算呼吸、F0、OQ、尖锐度、扰动、zipper、声门动作和 sheen | `human_voice.rs:2454–2796` |
| 每个内部样本 | 声门面积 → FDTD → 抽取 → 增益 → DC → spoken propagation → 限幅 | `human_voice.rs:2371–2411` |

**重要结论** 优化器搜索的大部分字段是控制基值。最终每周期实际使用的声门参数还经过动态变换、叠加和二次 clamp。

---

### 1.3 已确认的参数覆盖缺陷

#### P1-01　无权重同步也会改变女声

普通路径：

```text
set_spoken_english(true)
→ directivityDb = -0.60
→ set_cavity_weights(None)
→ sync_spoken_cavity_voice()
→ directivityDb = -1.65
```

见 `render.rs:708–715`，`human_voice.rs:1308–1313,1392–1405,1740–1741`。

daemon 在 `disable_cavity=true` 时完全跳过权重 setter，保留 `−0.60`。见 `render.rs:1563–1581`。

| 女声路径 | directivityDb 参数 | 高频搁架实际目标 |
|---|---:|---:|
| 纯物理 daemon 默认 | −0.60 | −2.40 dB |
| 普通 text，无 Conformer | −1.65 | −3.45 dB |
| 英语 V5/V8 活跃状态 | −2.10 | −3.90 dB |

实际公式见 `human_voice.rs:591–594`。

**修复建议** 将纯物理声源初始化和 cavity 模型匹配预设解耦。关闭或清除权重时保留明确的物理基线，避免 setter 顺带改变音色。

#### P1-02　只调整一个传播字段，会重置另外三个

`set_v2_tuning()` 的判断是四项组合判断，只要其中一个满足条件就重新构建整组滤波参数。

| 输入 | 缺失字段使用值 |
|---|---|
| `propHpHz` | 0 |
| `propMidHz` | 950 Hz |
| `propMidDb` | −2.5 dB |
| `propWet` | 0.17 |

见 `human_voice.rs:1490–1496`。

这里已经存在一个可以确定的实际配置误差。

- Iter1 女声配置仅设置 `propHpHz=145`，见 `route_a_iter1.json:2–8`。
- 直接执行该配置时，`propWet` 因整组重建变成 `0.17`。
- 优化器把同一配置转换为向量时，将缺失的女声 `propWet` 补为 `0.13`，随后输出完整字典，见 `opt_cmaes_surrogate.py:46,117–137,555–563`。

**因此，优化器所称的 Iter1 女声 anchor 与原始稀疏 Iter1 配置存在确定的参数差异。** 该差异还会进入 WER 门槛计算，见 `opt_cmaes_surrogate.py:684–697`。

#### P1-03　Velvet 反射从零恢复存在确定性 Bug

代码只在 `old_wet > 1e-9` 时按比率缩放 `velvet_taps`，普通 12 taps 则每次从原始系数重建。

见 `human_voice.rs:563–577`。

```text
wet = 0.17 → 0       velvet_taps 全部归零
wet = 0    → 0.17    不再执行恢复缩放
```

随后 `propVelvet=1` 时，反射路径仍为零。

当前优化空间 `propWet≥0.02`，且 daemon 每个 job 创建新对象，所以标准搜索不触发这一缺陷。复用 HumanVoice、动态调参或调用关闭/恢复接口时会触发。见 `opt_cmaes_surrogate.py:46`，`render.rs:1550`。

建议保存未乘 wet 的标准化 velvet 系数，每次按绝对值生成。

#### P1-04　高 F0 喉位提升在接触修正后丢失

```rust
let mut x = self.effective_artic();
// 对女性高 F0 增加 larynx
self.airway.apply(&x, dt);
if self.enforce_contacts() {
    let x = self.effective_artic();
    self.airway.reapply(&x);
}
```

见 `human_voice.rs:2494–2504,2811–2837`。

第二次 `effective_artic()` 没有重加高 F0 喉位提升。任何发生舌尖或舌体接触修正的控制周期，都可能丢失该项调制。

当前 56D 没有搜索 `highF0Larynx`，扩维前应先修复。

#### P1-05　V2 和 profile 存在静默吞参

| 问题 | 实际表现 | 证据 |
|---|---|---|
| 未知 profile 字段 | 结构体未启用 `deny_unknown_fields`，拼写错误可能被忽略 | `profile.rs:52–69` |
| 未知 V2 字段 | 同样采用宽松反序列化 | `human_voice.rs:734–783` |
| V2 类型错误 | `if let Ok(v2)` 失败后继续渲染，没有返回错误 | `render.rs:1583–1587` |
| `srcDriftFix` 类型 | Rust 字段是 `f64`，应传 `1.0`，误传 JSON 布尔值会导致反序列化失败 | `human_voice.rs:774–775,1507`，`render.rs:1583–1587` |
| 普通 texts 的 V2 | 未进入解析路径 | `render.rs:864–965` |
| daemon 错误的 override | 部分 `.ok()` 直接吞掉解析错误 | `render.rs:1019,1124–1127,1609–1621` |
| `two_mass:false` | 只要键存在就尝试读取内部 `enabled`，读取不到时默认 `true` | `render.rs:1588–1590` |
| 非英语动态规划 | `needs_replan` 被 `cached.english_speech` 总开关挡住 | `render.rs:1623–1647` |
| `seg_durs` 数量不匹配 | 整组不应用 | `render.rs:725–739,1143–1156` |

已发现仓库内的具体例子：`run_p0_ablation.py:80–90,106–114` 仍提交 `volAreaFix`，当前 `SpokenV2Tuning` 和 `set_v2_tuning()` 没有该字段。对当前 HEAD 而言，这个键不会产生预期控制效果。不能据此倒推旧二进制的行为。

建议给 daemon 增加严格模式，返回实际接受字段、拒绝字段、最终物理参数和触发的 clamp。

#### P1-06　F0 存在多套优先级

| 状态 | F0 优先级 |
|---|---|
| 普通文本计划 | align → profile → body → 环境倍率 |
| daemon voice 初始化 | profile → cached F0 → 环境倍率 |
| daemon 非情绪重规划 | cached align → clamped profile → cached F0，再乘倍率 |
| daemon 情绪重规划 | clamped profile → cached align → cached F0，再乘倍率 |
| 最终声源 | profile 的 F0 可再次覆盖 `voice_style()` 已写入的 F0 |
| 控制器 | 计划手势与源 F0 加权融合，再叠加 pressure coupling |

证据为 `render.rs:482–493,685–688,1545–1556,1649–1653`，`human_voice.rs:1971–1975,2473–2479,2778–2786`。

另外：

- 普通 CLI 的 base F0 在 `profile.clamped()` 前读取。`render.rs:685–709,740`。
- `f0_track` 会先删除原 F0 目标，再逐点过滤非法值；若输入非空但没有合法点，原有 F0 也已被删除。`render.rs:591–627`。
- `apply_f0_track()` 限制在 `[50,450]`，profile 的 `f0Hz` 为 `[60,340]`，情绪合成又先限制为 `[45,420]`。`render.rs:605`，`profile.rs:242,474`。

建议分离 `planner_f0`、`source_rest_f0`、`effective_f0`，明确每层是否应该采用相同的倍率和边界。

#### P1-07　情绪 profile 的边界和正式 profile 不一致

| 参数 | 情绪函数边界 | profile 最终边界 |
|---|---:|---:|
| `f0Hz` | 45–420 | 60–340 |
| `rate` | 0.50–1.80 | 0.68–1.45 |
| `accent` | 0.05–0.45 | 0.08–0.45 |
| `roughness` | 0–0.40 | 0–0.35 |
| `epilarynx` | 0.30–1.15 | 0–1 |
| `openSkew` | 0.60–2.00 | 0.55–1.85 |
| `tailOq` | −0.20–0.25 | −0.32–0.20 |
| `f0PerCm` | 0–1.60 | 0–1.20 |

见 `profile.rs:138,148,165,212,218,242–244,473–503`。

二次 clamp 会改变情绪合成结果。普通 CLI 又可能提前读取未经第二次 clamp 的 F0，造成计划和声源不一致。

#### P1-08　`clear_voice_profile()` 无法完整恢复默认状态

`clear_voice_profile()` 清除 setting、fold、部分传播与 airway，然后重新调用当前 spoken 模式。见 `human_voice.rs:2167–2179`。

问题在于：

- `set_spoken_english(true)` 不清空已有 `v2_tuning`、部分 V2 网络状态，完整清零分支只在 `!on` 运行。`human_voice.rs:1623–1658`。
- 重设 SourcePatch 只写 breathiness、tension、brightness，保留已有 pressure、roughness、F0 等字段。`human_voice.rs:1778–1783,862–866`。
- `set_zipper_config()` 没有同步 `corr_perturb`，该参数只在 spoken 控制分支写入。`human_voice.rs:1530–1549,2655`。关闭 spoken 后，声门内部仍会检查 `corr_perturb`，见 `glottis.rs:382–400`。

这是持久化 Synthesizer 实例的状态残留问题。daemon 的 fresh voice 模式降低了当前优化器受影响的风险。

#### P1-09　缓存、元数据与输出管理

| 缺陷 | 影响 | 证据 |
|---|---|---|
| `reload_conformer` 不清计划 | 新旧模型生成的计划可以混用 | `render.rs:1257–1279,1719` |
| plan 批量提交中途失败 | 前面已成功插入的计划不回滚 | `render.rs:1437–1453` |
| Python 计划缓存只认 id | 相同 id 改变文本或 body 时可能复用旧计划 | `eval_harness.py:235–248` |
| `encode_features` 参数与真实计划不同 | F0 declination、呼吸动态等不一致 | `render.rs:1167–1173,1313–1318` |
| `plan_info` 未恢复完整语音规划参数 | 不能直接视为最终渲染计划 | `render.rs:1400–1415` |
| `no_cavity_spans=true` 与 `save_meta=true` | 后者仍触发 spans 创建；若 cavity 开启，仍可安装 spans | `render.rs:1723–1737` |
| `cavmeta` 中声道比例 | 未显式提供时记录 1.0，未体现女声默认 `.95/1.06` 及额外 `.99` | `human_voice.rs:1722–1723,2152–2158`，`render.rs:1757–1772` |
| stem 重复或缺失 | 多线程任务可能同时写相同 WAV，缺省 stem 都为 `out` | `render.rs:841–853,968–976,1483–1495,1753–1755` |
| 非有限波形 | PCM16 输出时直接置零，后续 GAN 再进行 `nan_to_num` | `wav.rs:24–34`，`gan_discriminator.py:49–53` |

最后一项尤其影响优化可靠性。引擎数值异常应在原始浮点输出边界计数并明确判失败。

---

## 二、CHCV 残留与男女声不对称陷阱全清单

### 2.1 性别判断存在五套判据

| 判据 | 条件 | 使用位置 |
|---|---|---|
| 主物理解剖 | `open_phase < 0.065` 为男性 | `human_voice.rs:597–601,1104,1168` |
| 声门端口几何 | `open_phase >= 0.02` 使用女性几何 | `human_airway.rs:712–726` |
| 梨状窝、齿擦音 | `open_phase >= 0.065` | `human_airway.rs:688–694,1679` |
| Conformer / 特征编码 | `mix.female >= 0.5 || f0 > 145` | `render.rs:291–300,1298–1299` |
| 情绪分类 | `mix.female >= 0.5 || profile.f0_hz > 145` | `render.rs:567–578` |
| cavity profile 分类 | `!male_presence && cav_f0 >= 155` | `human_voice.rs:2151–2154` |
| aspiration 连续插值 | 根据 body.scale 在 `.9–1.0` 间插值 | `human_airway.rs:1555–1559` |

实际 body 参数如下。

| 解剖参数 | 男性 | 女性 | 儿童 |
|---|---:|---:|---:|
| scale | 1.00 | 0.90 | 0.74 |
| pharynx | 1.00 | 0.88 | 0.80 |
| fold_length | 1.00 | 0.67 | 0.35 |
| open_phase | 0 | 0.13 | 0.13 |

`human.rs:288–290,350–354,374–394`。

**确定的混合体陷阱** 当 `0.02≤open_phase<0.065` 时，主声源选择男性配置，声门端口却采用女性尺寸。

现有 `nasal_narrator` 明确使用 `BodyMix::new(0.25,0.0)`，计算得到 `open_phase=0.0325`，正好落在冲突区间。见 `profile.rs:376–388`。

另一个例子是 `warm_alto`，女性 body、152 Hz。Conformer 按女性分类，profile 生成的 cavity 元数据按男性分类。见 `profile.rs:342–356`，`render.rs:292`，`human_voice.rs:2153`。

`foldOpenPhaseBias` 只改变有效 OQ 使用的 open phase，不改变以上解剖分支。见 `human_voice.rs:1290–1295,2122–2124`。

---

### 2.2 真正的 CHCV 耦合与残留

#### `sync_spoken_cavity_voice()` 完整硬编码表

`human_voice.rs:1367–1406`。

| 参数 | 男性普通状态 | 男性英语非因果 | 女性普通/无权重 | 女性英语 V5/V8 |
|---|---:|---:|---:|---:|
| propHpHz | 0 | 0 | 保留 | 保留 |
| propMidHz | 950 | 950 | 保留 | 保留 |
| propMidDb | −2.5 | −1.0 | 保留 | 保留 |
| propWet | .17 | .17 | 保留 | 保留 |
| openAspLow | 保留 | 保留 | .28 | .08 |
| openAspiration | 保留 | 保留 | .16 | .06 |
| chestTilt | 保留 | 保留 | −.56 | −.48 |
| directivityDb | 保留 | 保留 | −1.65 | −2.10 |
| posteriorGap | 保留 | 保留 | .050 | .025 |
| returnJitter | 保留 | 保留 | .12 | .25 |
| zipperWedge | 保留 | 保留 | .26 | .22 |
| returnFilletMs | 保留 | 保留 | .078 | .060 |
| openSkew | 保留 | 保留 | 1.34 | 1.50 |

触发点全部列于下表。

| 触发点 | 结果 |
|---|---|
| `set_cavity_weights` | spoken 下无条件同步，包含传 None 的情况。`human_voice.rs:1308–1313` |
| `set_cavity_enabled` | spoken 下切换时同步，可能覆盖已经应用的 profile。`human_voice.rs:1317–1321` |
| `set_cavity_lang` | spoken 下切换语言时同步。`human_voice.rs:1434–1438` |
| `set_spoken_english(true)` | 已有活跃 V5 或非因果 cavity 时同步。`human_voice.rs:1768–1771` |

#### cavity 执行分支穷举

| 分支 | 实际约束 | 证据 |
|---|---|---|
| 初始化 | `cavity=None`，`cavity_enabled=true` | `human_voice.rs:359–367` |
| V5 活跃判断 | enabled 且对象存在且 V5 active | `human_voice.rs:380–382` |
| 非因果判断 | enabled 且对象存在且 noncausal active | `human_voice.rs:383–385` |
| 48 kHz V8 | 容差 1 Hz 且有 V8 权重 | `cavity.rs:1037–1041` |
| 每样本处理 | enabled、对象存在且为因果时执行 `step_at` | `human_voice.rs:528–536` |
| 整句处理 | spoken、enabled、对象存在，再进入非因果实现 | `human_voice.rs:386–390,1336–1340` |
| GPU stage1 | spoken 和 enabled 双重检查 | `human_voice.rs:392–396,1344–1348` |
| GPU stage2/3 | 外层只检查 spoken，内层只要求对象存在 | `human_voice.rs:398–402,1352–1364` |
| 延迟 | 非 spoken 或关闭时为零，非因果对象也返回零 | `human_voice.rs:404–408,1325–1327` |
| 条件数据 | 可保留语言、LoRA、各语种权重、voice condition、emotion、spans | `human_voice.rs:410–495` |
| reset | 即使当前 bypass，已加载对象仍会被 reset | `human_voice.rs:539–550` |

**应当明确区分两类残留。** 上述同步逻辑具有源码直接证实的 CHCV 依赖。其余大量男女声硬编码确实存在，但仅凭当前源码无法证明它们全部源自 CHCV 训练适配。

---

### 2.3 HumanVoice 男女声全部主要数值分支

以下为 fresh voice、英语 spoken、daemon `disable_cavity=true`、无额外 profile 的基线。

#### 声门、闭合与压力

| 参数 | 男 | 女 | 来源 |
|---|---:|---:|---|
| `MALE_LEVEL / FEMALE_LEVEL` | .62 | .60 | `human_voice.rs:102–103,1622` |
| `gain_base` 解剖倍率 | 1 | .875 | `human_voice.rs:1192–1200` |
| 发声压力阈值 cmH₂O | 3.0 | 3.4 | `human_voice.rs:1659–1664` |
| tension | .45217 | .40766 | `human_voice.rs:1780` |
| brightness | .25648 | .25561 | `human_voice.rs:1781` |
| epilarynx | .8397 | .59 | `human_voice.rs:1183,1788` |
| foldOpenPhaseBias | .035 | .035 | `human_voice.rs:1772` |
| OQ offset | −.10 | −.12 | `human_voice.rs:1777,1992–1994` |
| 附加 closure sharpness | +.09 | 0 | `human_voice.rs:86,726–728` |
| 低 effort 时 sharpness slope | 默认 0 | 默认 .40 | `human_voice.rs:83,88,726,1301–1303` |
| highF0Oq | .36 | .36 | `human_voice.rs:119,1678` |
| phraseRough | .15 | .05 | `human_voice.rs:91,1621,1715` |
| 特定气门释放时间 | 常规 .02/.07 s | 特定条件 .032 s | `human_voice.rs:2514–2525` |
| 句末压力衰减 | 无对应分支 | 最多 9% | `human_voice.rs:2542–2553` |
| 高 F0 喉位提升 | 无 | 可选，195 Hz 以上，最多 .45 | `human_voice.rs:2495–2499` |

压力阈值并非简单硬切。下游实际采用 `0.8×threshold` 到 `1.6×threshold` 的 smoothstep，见 `glottis.rs:349–355`。

因此男声对应 2.4–4.8 cmH₂O，女声对应 2.72–5.44 cmH₂O。两者的弱声、起声和衰减响应本身就有区别。

#### Zipper 与源扰动

| 参数 | 男 | 女 | 来源 |
|---|---:|---:|---|
| mucosalLag | .02 | .01 | `human_voice.rs:639` |
| zipperWedgeMs | .265 | .26 | `human_voice.rs:640,1754` |
| adductionBias | .035 | .015 | `human_voice.rs:641` |
| returnFilletMs | .095 | .078 | `human_voice.rs:642,1755` |
| posteriorGap | 0 | .050 | `human_voice.rs:643,1750` |
| skew2 | .649 | .66 | `human_voice.rs:644` |
| sourceDrift | .050 | .080 | `human_voice.rs:1752,1762` |
| subglottalCouple | .35 | .55 | `human_voice.rs:1753,1763` |
| returnJitter | .14 | .12 | `human_voice.rs:1751,1761` |
| openSkew | 1.50 | 1.34 | `human_voice.rs:651,1756` |
| corrPerturb | .80 | 1.00 | `human_voice.rs:1757,1764` |
| tailOq | .040 | .045 | `human_voice.rs:1758,1765` |
| tailCreak | .06 | .06 | `human_voice.rs:1759,1766` |
| dpCouple | .80 | .80 | `human_voice.rs:646` |
| onsetCouple | .75 | .75 | `human_voice.rs:647` |
| oqDyn | 1.42 | 1.42 | `human_voice.rs:653` |
| glottalReturnAsym | −.07513 | −.07513 | `human_voice.rs:654` |

其他模式也有性别分流。`ZipperConfig::lombard()` 分别使用 `.03/.02` lag、`.16/.18` wedge、`−.01/0` adduction、`.06/.07` fillet、`.80/.72` skew2。当前 spoken 默认选择 conversational，见 `human_voice.rs:662–685,1744`。

#### 声道、噪声与传播

| 参数 | 男 | 女 | 来源 |
|---|---:|---:|---|
| mod0_mode | 0 | 1 | `human_voice.rs:1714,1729` |
| sonorantShadeScale | 1 | 1.35 | `human_voice.rs:1180,1727` |
| setting_bias.tb_x | 0 | +.07 | `human_voice.rs:1724` |
| setting_bias.jaw | 0 | −.03 | `human_voice.rs:1725` |
| lipBaffle | .50 | .72 | `human_voice.rs:1719,1732` |
| pharynxScale | 1 | .95 | `human_voice.rs:1723` |
| oralScale | 1 | 1.06 | `human_voice.rs:1723` |
| pharynxAreaScale | .76 | 1 | `human_voice.rs:1733` |
| oralAreaTaper | −.24 | 0 | `human_voice.rs:1733` |
| tractCos1 / 2 | .16 / .20 | 0 / 0 | `human_voice.rs:1734–1738` |
| fossaScale | 1 | .94 | `human_voice.rs:1722` |
| fossaAreaScale | 1 | 1.45 | `human_voice.rs:1722` |
| fossaAsym | 1 | 1.12 | `human_voice.rs:1722` |
| voicedNoiseScale | 1 | 1.40 | `human_voice.rs:1726` |
| chestTilt | −.34 | −.56 | `human_voice.rs:1740` |
| directivityDb | +2.15 | −.60 | `human_voice.rs:1741` |
| propWet | .17 | .13 | `human_voice.rs:300,1713` |
| sheenScale | .40 | .18 | `human_voice.rs:114,1614,1716` |
| sheen 基数 | 20 | 72 | `human_voice.rs:94–95,2736` |
| sheen 尾部提升 | .45 | .50 | `human_voice.rs:98–99,2736` |
| openAspiration | .08 | .16 | `human_voice.rs:1718,1731` |
| openAspLow | .14 | .28 | `human_voice.rs:1717,1730` |

特别注意，女声 `sheenScale=.18` 并不代表最终 sheen 比男性小。只计算静态基础项，男声为 `20×.40=8`，女声为 `72×.18=12.96`。实际还要乘 voicing、onset、tail、sonorant shade 和下游声门射流门控。见 `human_voice.rs:2735–2768`，`network.rs:2368–2412`。

---

### 2.4 女声 OQ 存在多层累积

这是我认为**最值得优先排查的声源机制**。

#### 第一层：静态 OQ

`human_voice.rs:722–731,1290–1303,2311–2329`：

\[
OQ_{\rm modal}=
\operatorname{clamp}
(0.78-0.36T+OP_{\rm effective}+OQ_{\rm offset},0.25,0.95)
\]

按源码默认值计算：

| 状态 | 男声 | 女声 |
|---|---:|---:|
| 原始 body.open_phase | 0 | .13 |
| 加 foldOpenPhaseBias | .035 | .165 |
| 默认静态 OQ | **.55222** | **.67824** |
| Iter3 搜索得到的 oqDelta | +.11959 | +.11984 |
| Iter3 静态 OQ | **.67181** | **.79808** |

Iter3 参数见 `route_a_iter3_v3ssl.json:77,138`。

男女声的 `oqDelta` 都已逼近搜索上界 `.12`。这能证明搜索结果靠近边界，不能据此认定继续增加 OQ 会改善自然度。

#### 第二层：声门偏置和压力

pitch-synchronous zipper 更新还会叠加：

- 内建 effort 项 `−0.18×eff_delta`。
- `adduction_bias`。
- `source_drift`。
- `corr_perturb`。
- `dp_couple`、`onset_couple`、`oq_dyn` 和 `f0_tilt_couple`。
- 外展开度和交替周期项。

最终有 `.28–.93`、`.22–.93`、`.94` 等多层限制，见 `glottis.rs:477–559`。

默认 `oq_dyn=1.42`，动态公式与 `oq_dyn==1.0` 的兼容分支系数不同。特别是压力上升项存在 `.06` 和 `.14` 等差异，见 `glottis.rs:512–554`。后续解锁该参数时需将 `1.0` 作为独立兼容点看待。

#### 第三层：高 F0 及尾部

`high_f0_oq=.36` 在 180 Hz 以上生效；`highF0Smooth` 会混合线性和渐近上限，同时在 195 Hz 以上缩短 zipper 时间。见 `glottis.rs:560–573,619–625`。

女声另有：

- `tailOq=.045` 进入 adduction、wedge、fillet、posterior gap 的动态更新。`human_voice.rs:2635–2642`。
- `src_spans` 影响 adduction、return asymmetry、posterior gap 和 return jitter。`human_voice.rs:2709–2721`。
- 句末压力衰减 9%，但 effort、creak 和 pressure-F0 coupling 使用的仍是 `source.pressure * gate`，未使用衰减后的 `p_lung`。`human_voice.rs:2551–2569,2724–2730,2781–2785`。

**这里存在两套压力语义。** 物理肺压受到女声尾部修正，而部分源参数继续使用未修正的驱动压力。应明确这是刻意解耦还是遗漏，再决定是否统一。

#### 第四层：一个容易漏掉的女性专属接触展宽

`human_voice.rs:2694–2707`：

```rust
let closing = 1.0 - clamp(gp.skew + gp.mucosal_lag, 0.45, 0.80);
let extra = self.airway.body.open_phase * contact;
gp.zipper_wedge =
    js_min(0.55, gp.zipper_wedge * (1.0 + extra / closing));
```

若 `contact=1`、`closing=.35`：

- 男性乘数为 1。
- 女性乘数约为 **1.3714**。

这里直接使用原始 `body.open_phase`。即使搜索 `foldOpenPhaseBias` 或 `oqDelta`，也无法消除这项接触展宽。

该分支仅在 zipper 开启且存在 `src_spans` 时进入，见 `human_voice.rs:2624,2656–2707`。因此同一物理 profile 换用不同的上游计划，也可能改变实际闭合形状。

---

### 2.5 Sonorant shade 的真实强度

固定参数见 `human_voice.rs:105–110`：

```text
SONORANT_SHADE_SCALE = 0.60
SONORANT_SHARP_CUT   = 0.42
SONORANT_SHEEN_CUT   = 0.50
```

门控由鼻腔开放、最窄口腔面积和 voicing 共同决定，见 `human_voice.rs:1576–1588`。

在门控达到 1 的情况下：

| 项目 | 男 | 女 |
|---|---:|---:|
| 最终 son | .60 | .81 |
| closure_sharpness 保留比例 | .748 | .6598 |
| sheen 保留比例 | .70 | .595 |
| open aspiration 保留比例 | .70 | .595 |

见 `human_voice.rs:2584–2587,2741–2765`。

此外，son 还会展宽 zipper wedge 和 fillet，且压低 `skew2`。见 `human_voice.rs:2632–2644`。

因此 `sonorantShadeScale` 对多个闭合及噪声机制同时生效。`.42` 的削减作用在上游 `closure_sharpness`，不能直接解释成同等百分比的声压衰减。

---

### 2.6 HumanAirway 隐藏不对称

#### ① 双重梨状窝长度缩放

女声首先在 `set_spoken_biomimetic()` 中设置 `spoken_fossa_scale=.80`，之后又通过 profile 叠加 `.94` 和双侧不对称。

见 `human_airway.rs:688–694,1026–1058`，`human_voice.rs:1722`。

未触及稳定下界时：

\[
L_{\rm base}=2k\times0.80\times fossaScale
\]

\[
L_1=L_{\rm base}\times asym,\quad
L_2=L_{\rm base}/asym
\]

在实际 48 kHz 输出、96 kHz 内部仿真条件下，使用 `C_SOUND=35000`、三个梨状窝单元和 `.97` 稳定系数，最短长度约为 **1.12758 cm**。

依据 `physics.rs:7`，`human_airway.rs:368,403–404,530,581,1040–1047`。

Iter3 女声配置 `fossaScale=.8325`、`fossaAsym=1.1192`，见 `route_a_iter3_v3ssl.json:116–118`。

计算得到：

| 项目 | 长度 |
|---|---:|
| 第一侧 | 1.34170 cm |
| 第二侧理论值 | 1.07112 cm |
| 第二侧实际下界 | **1.12758 cm** |

**这是已发生的搜索参数饱和。** 该配置下继续减小第二侧理论长度，不会继续缩短实际第二侧声道。

#### ② 女性声门端口几何

`human_airway.rs:176–177,712–726`：

| 参数 | 男 | 女 |
|---|---:|---:|
| 端口长度 | `.30×k` | `.20×k` |
| slit | `1.4×k` | `1.4×k×.80` |
| 成人实际默认长度 | .30 | .18 |
| 成人实际默认 slit | 1.40 | 1.008 |

之后 `foldLengthScale` 同时修改端口长度、slit 和声门振幅；`glottalSlitScale` 只追加 slit 缩放。见 `human_airway.rs:718–743`，`human_voice.rs:2118–2121,2294–2298`。

这两个字段都未进入 56D。

#### ③ 女性专属 RLC 频率选择性阻尼

女声初始化明确调用 `set_mod0_mode(1)`。见 `human_voice.rs:1708–1715`。

| 支路 | 频率 | Q | R | 作用区域 |
|---|---:|---:|---:|---|
| B2 | 1760 Hz | 1.40 | 760 | 咽腔及部分口腔 |
| B3 | 2950 Hz | 2.25 | 580 | 咽腔及口腔中段 |
| 可选支气管支路 | 1750 Hz | .85 | 1500 | 气管，默认 mode 1 未启用 |

参数见 `human_airway.rs:1475–1546`。

这两条女性默认支路在 setter 内直接写入网络。运行时还受节点体积、位置权重、`rlc_scale` 和面积门控影响。`network.rs:654,1277–1316,2138–2149,2232–2254`。

因此，前述 `mod0_mode` 确实生效。它是女声 1–3.5 kHz 缺口的重要候选原因，但阻尼量必须通过受控消融测量，不能直接把整个缺口归因于它。

**现成接口** `AirwayNetwork::set_rlc_scale(slot, scale)` 已支持 `[0,1.5]` 连续控制，见 `network.rs:1312–1316`。可以直接将 B2、B3 独立映射到 V2 调参层，避免重新设计求解器。

#### ④ 女性专属 `/s/` 分支

触发条件为：

```text
spoken_noise
&& body.open_phase >= .065
&& 1.45 < behind < 2.10
&& min_area < .25*k²
&& labiodental < .3
&& lateral < .2
```

`human_airway.rs:1679`。

触发后的全部差异：

| 操作 | 行为 | 证据 |
|---|---|---|
| 狭窄处噪声 | `cgain *= .20` | `human_airway.rs:1680–1689` |
| 齿源位置 | 当 `wt>.45`，允许齿源前移一个单元 | `human_airway.rs:1699–1709` |
| 高频上限 | `min(top×1.35,11400)`，普通 spoken 为 10800 | `human_airway.rs:1724–1733` |
| 高频通带起点 | 3400 Hz，普通为 1200 Hz | `human_airway.rs:55,1722–1730` |
| 齿源增益 | `1.65×alv_boost_scale` | `human_airway.rs:1730` |
| 频带再缩放 | 上下频率同时乘 `sibilantBandScale` | `human_airway.rs:1744–1749` |

还有一个下游隐藏分支：

`network.rs:2462–2479` 在 Flanagan 模式下，根据 `highpass_hz >= 3000` 选择二阶或四阶低通。

因此女性特殊 `/s/` 的滤波阶数切换点是：

\[
sibilantBandScale=3000/3400\approx0.88235
\]

当前搜索范围 `.75–1.32` 横跨该阈值，见 `opt_cmaes_surrogate.py:94`。

**这是搜索空间中的离散变化。** 同时男性正常齿源最高 HP 为 `1200×1.32=1584 Hz`，不会通过该参数进入相同分支。

另需注意，源码注释写女性上限 13.8 kHz，实际基础上限为 11.4 kHz，随后还会乘 profile 缩放。见 `human_airway.rs:1725–1729,1744–1749`。

#### ⑤ 其他 spoken 噪声分支

| 分支 | 实际行为 | 证据 |
|---|---|---|
| 解剖增益 | 狭窄和齿噪声按 `1/k³` 缩放，成人女性约为男性 1.372 倍 | `human_airway.rs:358–359` |
| aspiration 频带 | 男性 1700 Hz，女性 2500 Hz，按体型插值，可被 profile 替换 | `human_airway.rs:61–63,1555–1559` |
| voiced noise | 振动、内收和狭窄度联合门控，固定基础削减 .50 | `human_airway.rs:49,1585–1598` |
| voiced noise 上限 | 非单位 profile 总系数 clamp 到 `.10–1.25` | `human_airway.rs:1590–1594` |
| 双唇爆破 | 特定自注入补偿最高 2.8，唇齿音最高 3.2 | `human_airway.rs:1648–1653` |
| PTK 爆破 | `1+2×burst_w`，低通可拓展至 4200 Hz | `human_airway.rs:52,1657–1665` |
| 齿部爆破 | `1+burst_w` | `human_airway.rs:1740` |
| 停塞状态机 | 闭塞面积、外展阈值触发，18 ms 爆破衰减 | `human_airway.rs:1444–1467` |
| 非 spoken | 关闭 voiced noise、重置 stop/burst，绕过专属频带及增益 | `human_airway.rs:627–633,1464–1467,1595–1597,1724–1734` |

例如 `voicedNoiseScale=1.40` 在完整门控时实际系数为 `.5×1.4=.70`，未进入门控时则为 1。它没有全频全时段放大 40%。

---

### 2.7 其余 spoken 开关清单

为避免遗漏，以下列出不直接以性别命名的路径。

| 模块 | spoken 开启行为 | 证据 |
|---|---|---|
| 输出级 | 应用性别增益，进入 SpokenPropagation | `human_voice.rs:1622,2391` |
| 初始化/关闭 | 复位 sheen、phrase、V2、声道 profile、RLC、气门参数和传播状态 | `human_voice.rs:1612–1670` |
| 基础声门 | jitter floor .0018、shimmer floor 0、voice pole 45 Hz、chink 0 | `human_voice.rs:1666–1667,1772–1773` |
| 面积变化速度 | seal_rate 10、lip_open_rate 14 | `human_voice.rs:1668–1669` |
| 湍流 | constriction ×2.44474、teeth ×1.59133、glottis ×1.40 | `human_voice.rs:121–122,1671–1677` |
| 声源动态 | effort `.40/−.25`，压力-F0 `.52455`，scored glide 8 ms | `human_voice.rs:83,603–608,1678–1683` |
| 发音器 | zeta 1.10，Labiodental 保持 1 | `human_voice.rs:1690–1693,1917–1921` |
| 唇辐射 | aperture ×1.35 | `human_voice.rs:1694–1695` |
| 壁面 | 咽腔 `(3.20,2200,3e5)`，口腔 `(2.10,1300,3e5)` | `human_voice.rs:716–719,1698` |
| 壁面辐射 | 从 .55 调到 .26，气管 .08 | `human_airway.rs:91,180–182`，`human_voice.rs:1703–1707` |
| 鼻腔 | viscous 2.1，出口 3800 Hz 低通，周长 3.2 | `human_airway.rs:35–44,611–621` |
| 咽腔长度 | 固定 `.99×profile.pharynxScale`，受 CFL 下界限制 | `human_voice.rs:117,1701`，`human_airway.rs:1422–1429` |
| 生物声道 | 启用 vallecula、sphenoid、thermal、Flanagan、黏膜与默认唇面积 | `human_airway.rs:667–709` |
| 黏膜 | 两性共用 R 比例 .62、口腔权重 .32 | `human_voice.rs:1742`，`human_airway.rs:978–1001` |
| profile 面积 | 口腔面积、静态及动态 cos 按 voicing 和辅音保护门控 | `human_airway.rs:1218–1248,1253–1287,1291–1342` |
| phrase | 从全部 `breath` 手势收集最早起点和最晚终点 | `human_voice.rs:2238–2252` |
| 尾部 | phrase_tail 在全局跨度 72%–90% 激活 | `human_voice.rs:1521–1526,2589–2592` |
| 声门驱动 | 将当前 voicing 和 abduction 交给 airway | `human_voice.rs:2491–2493`，`human_airway.rs:637–640` |
| 鼻音压力 | 分支存在，但 `NASAL_PRESSURE_CUT=0`，当前无实际削减 | `human_voice.rs:112,2556–2564` |
| 阻碍音保护 | 动态计算 vowel_gate，仅扣减正的 foldOpenPhaseBias | `human_voice.rs:2594–2618` |
| 开相吸气 | 动态 `16×dyn_src_asp` 和 `22×dyn_src_asp` 两路 | `human_voice.rs:2743–2765` |
| 非 spoken 控制 | 清除 sheen、open sheen、低频 aspiration | `human_voice.rs:2769–2774` |
| speech tuning | effort、Labiodental、壁面基准和湍流基准按 spoken 分流 | `human_voice.rs:1813–1872` |
| profile 声道 | wall 和噪声系数从 spoken 基准重新构建 | `human_voice.rs:1923–1937,2021–2035` |
| 关闭与重开 | `clear_voice_profile()` 按现有 spoken 状态重新安装默认集 | `human_voice.rs:2167–2179` |

另外，`render speech` 的 IPA 规划虽然设置 `english_speech=true`，但没有调用 `set_spoken_english(true)`。`render vowels` 也走构造器默认声门。两者的女声默认 F0 分别是 200 和 205 Hz，英语文本默认是 168 Hz。见 `render.rs:377–418,523–529,2523–2535`。

中文、日文、芬兰语、土耳其语的普通入口均通过 `say_phrases(...,false)`，其中中日文还在 profile 解析前提前返回。见 `render.rs:1844–1851,1895–1936`。

---

### 2.8 上游神经运动控制与纯物理边界

仓库路线 A 合约允许发声前神经运动控制和离线判别器，禁止发声及之后的神经或文本后处理。见 `EXPERIMENT_LEDGER.md:3`。

当前流程仍保留：

- 可选 neural G2P。`render.rs:49–62`。
- Conformer 的韵律、呼吸和发音器预测。`render.rs:281–300`，`conformer.rs:1428–1467,1815–1854`。
- `head_src` 预测 `d_oq/d_asym/d_asp`，写入事先生成的数值运动计划。`conformer.rs:1857–1915`。
- 发声阶段读取 `src_spans`，通过确定性数学公式调整声门物理状态。`human_voice.rs:2656–2722`。

`src_spans` 分支还包含男性 `.65`、女性 `1.0` 的动态 aspiration 倍率，见 `human_voice.rs:2716–2720`。

在当前合约下，上述预先规划的运动控制可以保留。建议明确记录其版本和启用状态，避免把不同计划来源产生的变化误判为纯声学模块的收益。

---

## 三、代码与性能优化点，含 105 槽漏搜参数清单

### 3.1 SpokenPropagation 完整传播链

真实链路如下。

```text
声门面积驱动
    ↓
FDTD 声学网络
    ↓
Decimator
    ↓
output_gain
    ↓
25 Hz DC blocker
    ↓
propHpHz
    ↓
torso 低频搁架
    ↓
mid 峰值滤波
    ↓
directivity 高频搁架
    ↓
hf_air 13.5 kHz 低通
    ├────────────────── 直达声
    └→ 12/48 taps → air_lp 4.5 kHz → 反射声
                  ↓
              两路相加
                  ↓
        可选 cavity，路线 A 关闭
                  ↓
            峰值包络限幅
                  ↓
             tanh 软限幅
                  ↓
                WAV
```

见 `human_voice.rs:499–536,2371–2411`。

#### 固定与可调滤波器

| 模块 | 真实参数 | 可调性及限制 | 证据 |
|---|---|---|---|
| DC blocker | 25 Hz 一阶 | 固定，关闭 propHp 仍存在 | `human_voice.rs:1132–1134,2388–2391` |
| hp | 一阶，高通 | `fc≤1` 旁路，上限 `.42×fs` | `human_voice.rs:210–218,564` |
| torso | 低频搁架，Q=.707 | `fc=110–340`，增益 `2.5+4.5t` | `human_voice.rs:139–157,552–560` |
| mid | peaking，Q=1 | `450–2000 Hz`，实际增益 `midDb−1.5t` | `human_voice.rs:177–193,552–566` |
| directivity | 高频搁架，4800 Hz，Q=.707 | 实际增益 `−1.8+directivityDb`，限制 −7.8 至 +4.2 | `human_voice.rs:158–176,591–594` |
| hf_air | 二阶低通 13500 Hz | `fs>29700` 时生效，实际频率还受 `.42fs` 限制 | `human_voice.rs:194–209,346` |
| air_lp | 二阶低通 4500 Hz | `fs>10500`，只处理反射声 | `human_voice.rs:194–209,347,528` |
| 反射系数 | WET=.17，女性初始化 .13 | 实际允许 0–.45 | `human_voice.rs:300,568,1713` |

**两个值得特别注意的隐藏耦合。**

1. `chestTilt` 同时修改低频搁架和中频峰值。增加胸腔增益时，中频将受到额外削减。`human_voice.rs:557–560`。
2. `propMidDb` 在进入 chestTilt 修正前 clamp 为 `[-6,3]`，修正后没有再次 clamp。因此最终允许的中频增益范围为 **−7.2 至 +3.9 dB**。`human_voice.rs:557–566`。

#### 48 kHz 直达声频响计算

下表由当前源码中的 biquad 系数计算，采用

\[
20\log_{10}
\left|
\frac{b_0+b_1e^{-j\omega}+b_2e^{-2j\omega}}
{1+a_1e^{-j\omega}+a_2e^{-2j\omega}}
\right|
\]

对应 `human_voice.rs:139–224,499–505,552–594`。

数值包含 hp、torso、mid、directivity、hf_air，未包括 DC、总增益、声道、反射和限幅。单位 dB。

| 频率 | 默认男 | 默认女 | Iter3 男 | Iter3 女 |
|---:|---:|---:|---:|---:|
| 200 Hz | +0.39 | −0.09 | +4.67 | +2.50 |
| 950 Hz | −1.99 | −1.66 | −2.26 | −1.53 |
| 1760 Hz | −0.72 | −0.64 | −0.62 | −0.46 |
| 2950 Hz | −0.19 | −0.47 | −0.32 | −0.56 |
| 3500 Hz | −0.09 | −0.64 | −0.37 | −0.86 |
| 8 kHz | +0.08 | −2.41 | −1.24 | −3.47 |
| 12 kHz | −1.29 | −4.00 | −2.73 | −5.16 |
| 13.5 kHz | −2.67 | −5.40 | −4.12 | −6.56 |
| 16 kHz | −6.71 | −9.46 | −8.17 | **−10.63** |

Iter3 输入见 `route_a_iter3_v3ssl.json:71–73,91–106,132–134,152–167`。

其中固定 `hf_air` 本身在 8、12、13.5、16 kHz 的衰减分别约为 **0.21、1.62、3.01、7.06 dB**。

这给出两个重要的排查方向：

- 1–3.5 kHz 的直达传播衰减在 Iter3 女声的 1760、2950 Hz 处仅约 .46 和 .56 dB。应优先检查声源、RLC、声道和相对能量分布。
- 对 8–16 kHz，传播器本身已经存在明显衰减，尤其是 12 kHz 以上。应当单独测量固定空气低通和 directivity 的边际贡献。

上述数值是滤波器传递函数计算，无法直接等同于整句频带差异。

---

### 3.2 反射与 Velvet Noise 审计

#### 原始 12 taps

`human_voice.rs:284–309`。

| 延迟 ms | 1.4 | 4.2 | 5.9 | 7.8 | 9.5 | 11.8 | 14.5 | 17.9 | 22 | 26.5 | 32 | 39 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 系数 | −.18 | .28 | −.24 | .21 | −.17 | .15 | −.13 | .11 | −.09 | .07 | −.05 | .04 |

由系数可得：

- 系数和为零。
- 平方和为 `.31`。
- wet=.17 时，反射脉冲系数的 L2 范数约 `.09465`。
- wet=.13 时约 `.07238`。

它们是滤波前脉冲系数的统计量，并非实际语音的混响声压比。

#### Velvet 48 taps

`human_voice.rs:312–339`。

- 固定种子 `0x517cc1b7`。
- 48 个时间格，范围 1.5–41.5 ms。
- 每格固定伪随机位置。
- 正负交替符号。
- `exp(-t/.015)` 衰减。
- 去均值，再按照原始 12 taps 的平方和归一化。

混合方式为：

\[
r=(1-v)r_{12}+vr_{48}
\]

`human_voice.rs:508–525`。

**审计结论**

1. 两端反射核的系数能量一致，中间插值没有再进行能量归一化。因此 `propVelvet` 同时改变反射结构和有效反射能量。
2. `0<propVelvet<1` 时，每个输出样本扫描 12+48 个延迟项。该混合区间是真实 CPU 热路径。
3. 两性共用同一套固定时间结构，主要差别来自 wet 和前级频响。
4. `air_lp` 只作用于反射，不能把整条传播链解释为存在 4.5 kHz 总低通。

依据 `human_voice.rs:284–339,499–528`。

**建议**

- 保留默认确定性。
- 将标准化反射核与 wet 分离，修复零值恢复。
- 如果要求输出数学表达式严格一致，先做环形缓冲寻址及循环优化。
- 新的等能量 crossfade 会改变声学定义，应单独作为实验项。

---

### 3.3 总增益、软限幅和压缩

原始 `gain_base=5.5e-7`，女性 scale≤.9 的乘数为 `.875`。spoken 再乘 `.62/.60`。见 `human_voice.rs:102–103,1130–1134,1192–1200,1622`。

| 项目 | 男声 | 女声 |
|---|---:|---:|
| 构造器实际增益 | 5.5e−7 | 4.8125e−7 |
| spoken 实际增益 | **3.41e−7** | **2.8875e−7** |
| 相对男声静态增益 | 0 dB | **−1.445 dB** |

这只是固定人工增益差，解剖、声源和声道产生的输出幅度还会进一步变化。

#### 限幅器中的不可达分支

现有包络配置：

- 瞬时峰值更新。
- 25 ms hold。
- 200 ms 指数释放。
- `.75` 峰值约束。
- `.85` 以上 tanh 软限幅。

见 `human_voice.rs:1154–1157,2392–2411`。

在正常有限数值和当前 CLI 支持的采样率下，前级包络限幅使输出峰值上界约为：

\[
0.75/\exp[-1/(0.2f_s)]
\]

48 kHz 时约 `.750078`，低于 `.85`。

因此 **后级 tanh 对当前正常渲染波形实际上不可达**。注释中描述的上升沿 soft clip 也已被前级即时峰值更新阻断。

#### 对优化器的影响

`gan_discriminator.py:49–67` 和 `perceptual_scorer.py:68–91` 都进行 active-RMS 归一化；后者用于主参照损失。

所以单纯提高 `MALE_LEVEL/FEMALE_LEVEL` 无法直接解决当前目标的频带或 SFM 问题。静态增益依然会通过限幅器、量化和归一化前的信号行为影响最终结果。

建议增加以下只读遥测：

- 限幅前峰值和 RMS。
- 限幅触发样本占比。
- 平均及最大 gain reduction。
- 输出 crest factor。
- 按性别统计的限幅占比。

对应插入点为 `human_voice.rs:2384–2413`。

---

### 3.4 优化器与 105 槽真实映射

`profile.rs:104–119` 定义了 105 个 WASM 物理标量槽。planner 的 25 个标量、`base`、`phoneShift` 等另行保存，见 `profile.rs:53–69,241–267`。

逐项比对结果：

| 空间 | profile 维数 | V2 维数 | 总维数 |
|---|---:|---:|---:|
| 默认 `BASE_PARAM_SPACE` | 42 | 6 | 48 |
| `--v2-space` 新增 | 0 | 8 | 8 |
| 当前 56D | **42** | **14** | **56** |
| 引擎可用物理槽 | 105 | 23 | 128 |
| 未进入 56D | **63** | **9** | **72** |

依据 `profile.rs:119–239`，`human_voice.rs:737–783`，`opt_cmaes_surrogate.py:41–115,515,542`。

`--v3-fixes` 另外固定 `srcDriftFix=1.0`，它不增加搜索维度。见 `gan_discriminator.py:46`，`opt_cmaes_surrogate.py:586`。

逐项检查还确认：

- 当前 42 个 profile 搜索键都能匹配真实 Rust 字段。
- 当前 14 个 V2 搜索键都存在。
- 105 个物理槽全部在 `apply_voice_profile()` 内有接收位置。
- 42 个 profile 搜索边界都处于 profile 声明边界内。其中只有 `oralMucosa` 和 `chestTilt` 两端完全覆盖声明范围。

以上核对依据 `profile.rs:122–239`，`human_voice.rs:1883–2148`，`opt_cmaes_surrogate.py:43–105`。

---

### 3.5 当前 42 个 profile 参数边界完整核对

表中左侧是优化范围，右侧是 Rust profile 声明范围。

| 参数 | 优化范围 | Rust 范围 | 证据 |
|---|---:|---:|---|
| pharynxScale | .86–1.16 | .80–1.25 | `opt_cmaes_surrogate.py:50`，`profile.rs:122` |
| oralScale | .90–1.16 | .82–1.22 | `opt_cmaes_surrogate.py:51`，`profile.rs:123` |
| pharynxAreaScale | .62–1.35 | .55–1.75 | `opt_cmaes_surrogate.py:52`，`profile.rs:160` |
| oralAreaTaper | −.38–.35 | −.45–.45 | `opt_cmaes_surrogate.py:53`，`profile.rs:167` |
| tractCos1/2 | ±.30 | ±.35 | `opt_cmaes_surrogate.py:54–55`，`profile.rs:185–186` |
| epilarynx | .25–.95 | 0–1 | `opt_cmaes_surrogate.py:56`，`profile.rs:138` |
| fossaScale | .75–1.35 | .60–1.60 | `opt_cmaes_surrogate.py:57`，`profile.rs:170` |
| fossaAreaScale | .55–1.80 | .40–2 | `opt_cmaes_surrogate.py:58`，`profile.rs:171` |
| fossaAsym | .78–1.30 | .72–1.38 | `opt_cmaes_surrogate.py:59`，`profile.rs:210` |
| valleculaScale / sphenoidScale | .20–2 | 0–2.50 | `opt_cmaes_surrogate.py:60–61`，`profile.rs:126–127` |
| nasalCoupling | .55–1.45 | .35–1.80 | `opt_cmaes_surrogate.py:62`，`profile.rs:128` |
| wallMassScale | .65–1.40 | .40–1.60 | `opt_cmaes_surrogate.py:64`，`profile.rs:132` |
| pharynxWallR / oralWallR | .55–1.85 | .35–2.40 | `opt_cmaes_surrogate.py:65–66`，`profile.rs:130–131` |
| mucosaHz | 480–900 | 450–950 | `opt_cmaes_surrogate.py:67`，`profile.rs:159` |
| mucosaR | .25–2.20 | .14–2.40 | `opt_cmaes_surrogate.py:68`，`profile.rs:158` |
| oralMucosa | 0–1 | 0–1 | `opt_cmaes_surrogate.py:69`，`profile.rs:205` |
| thermalLossScale | .20–2.30 | 0–2.50 | `opt_cmaes_surrogate.py:70`，`profile.rs:133` |
| thermalHz | 1400–5200 | 1100–6500 | `opt_cmaes_surrogate.py:71`，`profile.rs:194` |
| lipBaffle | .35–1.80 | .20–2.20 | `opt_cmaes_surrogate.py:72`，`profile.rs:193` |
| tracheaRad | 0–.35 | 0–.50 | `opt_cmaes_surrogate.py:73`，`profile.rs:135` |
| chestTilt | −.60–.80 | −.60–.80 | `opt_cmaes_surrogate.py:74`，`profile.rs:225` |
| chestFreqHz | 125–320 | 110–340 | `opt_cmaes_surrogate.py:75`，`profile.rs:237` |
| directivityDb | −6–3.8 | −6–6 | `opt_cmaes_surrogate.py:76`，`profile.rs:236` |
| zipperWedgeMs | .12–.55 | .06–1.15 | `opt_cmaes_surrogate.py:78`，`profile.rs:151` |
| returnFilletMs | .03–.28 | .02–.80 | `opt_cmaes_surrogate.py:79`，`profile.rs:152` |
| openSkew | .75–1.75 | .55–1.85 | `opt_cmaes_surrogate.py:80`，`profile.rs:212` |
| oqDelta | −.10–.12 | ±.18 | `opt_cmaes_surrogate.py:81`，`profile.rs:149` |
| posteriorGap | 0–.08 | 0–.10 | `opt_cmaes_surrogate.py:82`，`profile.rs:175` |
| mucosalLag | −.04–.05 | −.06–.08 | `opt_cmaes_surrogate.py:83`，`profile.rs:154` |
| glottalReturnAsym | −.45–.30 | −.58–.40 | `opt_cmaes_surrogate.py:84`，`profile.rs:223` |
| subglottalCouple | −.20–.85 | −.40–1 | `opt_cmaes_surrogate.py:85`，`profile.rs:224` |
| openAspiration | 0–.60 | 0–5 | `opt_cmaes_surrogate.py:86`，`profile.rs:180` |
| openAspLow | 0–.80 | 0–2.50 | `opt_cmaes_surrogate.py:87`，`profile.rs:195` |
| sheenScale | .10–1.80 | 0–3 | `opt_cmaes_surrogate.py:88`，`profile.rs:155` |
| aspirationHz | 1100–4200 | 900–4800 | `opt_cmaes_surrogate.py:90`，`profile.rs:234` |
| teethNoiseScale | .35–1.50 | .35–2 | `opt_cmaes_surrogate.py:91`，`profile.rs:206` |
| voicedNoiseScale | .35–1.80 | .25–2.20 | `opt_cmaes_surrogate.py:92`，`profile.rs:235` |
| constrictionNoiseScale | .45–1.65 | .35–2 | `opt_cmaes_surrogate.py:93`，`profile.rs:207` |
| sibilantBandScale | .75–1.32 | .72–1.35 | `opt_cmaes_surrogate.py:94`，`profile.rs:216` |

**边界较窄本身不构成缺陷。** 真正需要处理的是运行时饱和、缺失维度、错误默认值和依赖条件。

尤其需要避免直接把 zipper 和 fillet 扩到 profile 的最大值。控制器在动态调整后仍把 wedge 限制在 `.05–.55`、fillet 限制在 `.02–.28`。见 `human_voice.rs:2629–2642`。

---

### 3.6 V2 搜索参数与运行时边界

| 参数 | 搜索范围 | 实际行为 | 证据 |
|---|---:|---|---|
| propHpHz | 0–220 | ≤1 旁路 | `opt_cmaes_surrogate.py:43`，`human_voice.rs:210–217` |
| propMidHz | 500–1800 | 450–2000，≤100 回退 950 | `opt_cmaes_surrogate.py:44`，`human_voice.rs:565,1491` |
| propMidDb | −5.5–3 | 基值 −6–3，再受 chestTilt 修正 | `opt_cmaes_surrogate.py:45`，`human_voice.rs:560,566` |
| propWet | .02–.35 | 0–.45 | `opt_cmaes_surrogate.py:46`，`human_voice.rs:568` |
| obstruentProtect | 0–1 | 0–1，控制率再次 clamp | `opt_cmaes_surrogate.py:47`，`human_voice.rs:1487,2609` |
| highF0Smooth | 0–1 | 0–1，有效性取决于 F0 | `opt_cmaes_surrogate.py:48`，`glottis.rs:560–573,619–623` |
| propVelvet | 0–1 | 0–1 | `opt_cmaes_surrogate.py:98`，`human_voice.rs:580–581` |
| wallRadHpHz | 0–320 | ≤0 旁路，作用于壁面辐射 | `opt_cmaes_surrogate.py:99`，`network.rs:1149–1157` |
| thermalLoScale | 0–2.4 | 正数时乘 `3.6e-5` | `opt_cmaes_surrogate.py:100`，`human_voice.rs:1498–1503` |
| thermalLoHz | 300–1400 | 正式 fallback 为 700，scale=0 时无效 | `opt_cmaes_surrogate.py:101`，`human_voice.rs:1498–1503` |
| ventricleArea | 0–.40 | 0–.50，零关闭 | `opt_cmaes_surrogate.py:102`，`human_airway.rs:1082–1090` |
| sublingualArea | 0–.45 | 0–.60，持续按舌尖和卷舌动态调制 | `opt_cmaes_surrogate.py:103`，`human_airway.rs:1091–1098,1436–1442` |
| buccalArea | 0–.45 | 0–.70 | `opt_cmaes_surrogate.py:104`，`human_airway.rs:1099–1105` |
| alvBoostScale | .25–1.35 | `.25–1.50`，0 回退 1；仅女性特定齿擦音生效 | `opt_cmaes_surrogate.py:105`，`human_airway.rs:1109–1110,1679,1727–1730` |

**确定的无效维度** 对纯男性 body，`alvBoostScale` 在当前条件下完全没有作用。标准 56D 男声搜索至多有 55 个直接可作用维度，其他条件性维度还可能进一步降低局部有效维数。

还有一处热损耗耦合：第二 RC 支路使用主热损耗的 `th_node` 掩码。如果把 `thermalLossScale` 扩展到零，主支路关闭时会清空掩码，即使 `thermalLoScale>0`，第二支路也无法在节点上生效。见 `human_airway.rs:882–891`，`network.rs:1107–1129,1136–1145,2214–2227`。

---

### 3.7 105 槽中全部 63 个漏搜参数

以下为实际差集。编号对应 `profile.rs` 的 WASM 槽位，字段使用 CLI 的 camelCase 名称。

#### 第一优先级：女声频带、SFM、OQ

| 槽位 | 字段 | 引擎边界 | 主要作用及证据 |
|---:|---|---:|---|
| 103 | `sonorantShadeScale` | 0–1.80 | 同时控制 closure、sheen 和 zipper。`profile.rs:238`，`human_voice.rs:2584–2587,2632–2644,2741–2765` |
| 53 | `sheenBandScale` | .45–1.65 | 修改声门高频及低频吸气噪声频带。`profile.rs:181`，`network.rs:731–743` |
| 20 | `tension` | .15–.85 | 直接改变 OQ、sharp、skew 和 adduction。`profile.rs:145`，`human_voice.rs:729,789–795,2625–2644` |
| 21 | `brightness` | 0–.80 | 调整闭合陡度、skew、wedge、fillet。`profile.rs:146`，`human_voice.rs:790–795,2626–2644` |
| 28 | `skew2` | .38–.92 | 直接进入 zipper 闭合尖锐度。`profile.rs:153`，`glottis.rs:578–587` |
| 88 | `foldOpenPhaseBias` | ±.18 | 改变有效开相，受阻碍音保护。`profile.rs:222`，`human_voice.rs:1290–1295,2615–2618` |
| 86 | `oqDyn` | .40–2.40 | 调节压力、起声、闭合时长和动态 OQ。`profile.rs:219`，`glottis.rs:512–554` |
| 51 | `effortOq` | −.85–.40 | 调节 OQ 对 effort 的斜率。`profile.rs:178`，`human_voice.rs:722–731` |
| 50 | `effortSharp` | 0–1 | 调节力度与闭合陡度关系。`profile.rs:177`，`human_voice.rs:2033–2035` |
| 54 | `f0TiltCouple` | −1–1.20 | 将相对 F0 联动到 OQ、尖锐度和闭合时长。`profile.rs:182`，`glottis.rs:498–501,541–547,588–590,632–635` |
| 55 | `returnJitter` | 0–.35 | 改变闭合时间的周期扰动。`profile.rs:183`，`glottis.rs:636–640` |
| 47 | `glottalNoiseScale` | .20–3 | 独立调整声门湍流。`profile.rs:174`，`human_voice.rs:2021–2024` |
| 11 | `lipRadiation` | .60–2.40 | 调整辐射口有效面积。`profile.rs:134`，`human_voice.rs:1938–1941` |
| 35 | `oralAreaScale` | .55–1.75 | 修改口腔基础截面。`profile.rs:161`，`human_airway.rs:1218–1248` |
| 36 | `lipAreaScale` | .50–1.85 | 调整唇端截面，改变出口负载。`profile.rs:162`，`human_airway.rs:1235–1248` |
| 41 | `tbXOffset` | ±.45 | 能覆盖女性固定 +.07。`profile.rs:168`，`human_voice.rs:1957–1959,2218–2220` |
| 17 | `jawOffset` | −.20–.25 | 能覆盖女性固定 −.03。`profile.rs:141`，`human_voice.rs:1951–1953,2212–2214` |
| 104 | `glottalSlitScale` | .50–1.80 | 独立控制声门 slit 几何。`profile.rs:239`，`human_airway.rs:722–743` |

共 18 槽。

特别需要纠正对 `sheenBandScale` 的简化理解。它并非单独调节一个 4.5 kHz 二阶低通。spoken 下使用四级低通，内部单级 pole 按 `1.48×lp_hz` 构建，同时低频吸气通道也随 `s` 在 `.70–1.45` 之间联动。见 `network.rs:732–743,2393–2413`。

#### 第二优先级：声门随机性、动态控制和局部几何

| 槽位 | 字段 | 引擎边界 | 证据 |
|---:|---|---:|---|
| 13 | larynxOffset | ±1 | `profile.rs:137`，`human_voice.rs:2186–2188` |
| 15 | rootOffset | ±.65 | `profile.rs:139`，`human_voice.rs:2189–2191` |
| 16 | velumBias | 0–.25 | `profile.rs:140`，`human_voice.rs:2192–2195` |
| 18 | lipProtOffset | −.25–.35 | `profile.rs:142`，`human_voice.rs:2215–2217` |
| 19 | pressure | 5–10.5 | `profile.rs:144`，`human_voice.rs:2537–2541,2569,2781–2785` |
| 22 | breathiness | 0–.35 | `profile.rs:147`，`human_voice.rs:2303,2311,2627–2642` |
| 23 | roughness | 0–.35 | `profile.rs:148`，`human_voice.rs:2339–2341,2592` |
| 25 | chinkScale | 0–1.50 | `profile.rs:150`，`human_voice.rs:2311` |
| 31 | tailCreak | 0–.70 | `profile.rs:156`，`human_voice.rs:2724–2730` |
| 37 | dpCouple | −.80–1.50 | `profile.rs:163`，`glottis.rs:512–554` |
| 38 | onsetCouple | 0–1.50 | `profile.rs:164`，`glottis.rs:531–554` |
| 39 | f0PerCm | 0–1.20 | `profile.rs:165`，`human_voice.rs:2781–2785` |
| 42 | tbYOffset | ±.35 | `profile.rs:169`，`human_voice.rs:2221–2223` |
| 45 | jitterFloor | 0–.015 | `profile.rs:172`，`human_voice.rs:2620` |
| 46 | shimmerFloor | 0–.12 | `profile.rs:173`，`human_voice.rs:2621` |
| 49 | sourceDrift | 0–.14 | `profile.rs:176`，`glottis.rs:478–482` |
| 81 | voicePoleHz | 18–95 | `profile.rs:213`，`glottis.rs:312–314,350–355` |
| 82 | phraseRough | 0–.45 | `profile.rs:214`，`human_voice.rs:2590–2592` |
| 83 | articZeta | .75–1.65 | `profile.rs:215`，`human_voice.rs:1917–1921` |
| 85 | tailOq | −.32–.20 | `profile.rs:218`，`human_voice.rs:2629–2642` |
| 87 | foldLengthScale | .50–1.65 | `profile.rs:221`，`human_voice.rs:2295–2298` |
| 92 | chestSubharm | 0–.45 | `profile.rs:226`，`glottis.rs:363–365,401–410` |

共 22 槽。

#### 第三优先级：扩展声道形状和解剖参数

| 槽位 | 字段 | 数量 | 证据 |
|---|---|---:|---|
| 2 | tracheaScale | 1 | `profile.rs:124`，`human_airway.rs:835–839` |
| 3 | nasalScale | 1 | `profile.rs:125`，`human_airway.rs:841–845` |
| 58–63 | tractCos3–8 | 6 | `profile.rs:187–192` |
| 67–74 | tractCos9–16 | 8 | `profile.rs:197–204` |
| 79 | tracheaAreaScale | 1 | `profile.rs:211`，`human_airway.rs:1062–1070` |
| 93–95 | dynJawCos1–3 | 3 | `profile.rs:227–229` |
| 96–97 | dynTbxCos1–2 | 2 | `profile.rs:230–231` |
| 98 | dynOpenDamp | 1 | `profile.rs:232`，`human_airway.rs:1333–1342` |

共 23 槽。

**合计 18＋22＋23＝63 个未搜索的物理槽。**

静态 cos 系数最终合成的 log-area 修正限制在 `±.52`，且有会厌、最小面积、voicing 及辅音保护门控。见 `human_airway.rs:928–972,1253–1287`。因此不建议一次性开放全部 14 个高阶系数。

---

### 3.8 V2 另外九个未搜索字段

| 字段 | 建议优先级 | 现有实现 |
|---|---|---|
| `closureRebound` | 极高 | 控制高 F0 闭合回弹和 fillet。`human_voice.rs:781,1515`，`glottis.rs:601–602,626–628` |
| `viscHiScale` | 高 | 高频黏滞耗散支路。`human_voice.rs:777,1508–1513` |
| `viscHiHz` | 高 | 上述支路拐点，缺省 2400 Hz。`human_voice.rs:779,1509` |
| `jetVortex` | 高 | 声门射流及其他湍流的功率门控。`network.rs:2381–2389,2448–2456` |
| `syllAsymDyn` | 高 | 力度、压力及阻碍音门控的动态不对称。`glottis.rs:595–600` |
| `highF0Larynx` | 女声高 | 修复前述 reapply 后再开放。`human_voice.rs:745,2495–2504` |
| `maleDownSlope` | 男声高 | male 低 effort 闭合控制。`human_voice.rs:741,1302–1303` |
| `lipRadFix` | 独立消融 | 辐射输出方程混合。`network.rs:1160–1163,2328–2330` |
| `srcDriftFix` | 固定版本契约 | `>0.5` 切换漂移时钟。`human_voice.rs:775,1507`，`glottis.rs:327–334,478–482` |

已有 P1 消融提供了选择顺序的证据：

- `closureRebound=.5` 的 dev16 综合 z_gan 从 `.236` 提升至 `.282`，UV2 从 `2.5861` 到 `2.5962`。
- `viscHiScale` 改善记录中的三个 GAN 头，但伴随轻微 UV2 回退。
- `jetVortex=1` 在记录中改善男性 UV2，女性 UV2 略降。

见 `EXPERIMENT_LEDGER.md:28–34`。这些是已有实验记录，不能当作新组合的收益保证。

---

### 3.9 女声现有缺口与建议搜索顺序

仓库已保存的 held16 女性结果：

| 配置 | 1–3.5 kHz | 3.5–8 kHz | 8–16 kHz | SFM 0.5–4 kHz | UV2 |
|---|---:|---:|---:|---:|---:|
| B0 | −13.32 | −11.47 | −20.59 | .0648 | 2.5341 |
| Iter2_v2gan | −13.41 | −13.32 | −21.16 | .0784 | 2.4841 |
| Iter3_v3ssl | −13.65 | −14.66 | −22.40 | .0756 | 2.2440 |
| B_ref | −9.76 | −14.96 | −16.02 | .1109 | 3.5956 |
| Iter3 − B_ref | **−3.89** | **+.30** | **−6.38** | **−.0353** | −1.3516 |

数据来源：

- `runs/B0_pure_fdtd/metrics.json:792–804`
- `runs/RouteA_Iter2_v2gan/metrics.json:939–951`
- `runs/RouteA_Iter3_v3ssl/metrics.json:966–978`
- `runs/B_ref_chcv0008/metrics.json:792–804`

这里的频带 dB 是带内功率占总功率的对数，并非绝对声压；SFM 是活动帧功率谱的几何均值与算术均值之比。见 `eval_harness.py:133–163`。

**关键观察** Iter3 的 3.5–8 kHz 已接近参考，而低一段和高一段仍明显不足。建议避免仅靠全局增加噪声、亮度或高架增益来同时解决三个问题。

| 建议轮次 | 首批变量 | 目标 |
|---|---|---|
| A | B2/B3 独立 RLC scale、sonorantShadeScale、tbXOffset、jawOffset | 定位 1–3.5 kHz 声道损失。`human_airway.rs:1475–1523`，`human_voice.rs:1724–1727` |
| B | tension、brightness、skew2、foldOpenPhaseBias、oqDyn、closureRebound | 调整闭合和高 F0 OQ。`human_voice.rs:722–731,2624–2655`，`glottis.rs:477–628` |
| C | sheenBandScale、glottalNoiseScale、returnJitter、effortOq | 观察 SFM、谐波间能量和气声。`network.rs:731–743,2368–2412` |
| D | directivityDb、hf_air 物理衰减参数、lipRadiation、lipAreaScale、sibilantBandScale | 修复高频，同时约束已较接近的 3.5–8 kHz。`human_voice.rs:343–347,591–594`，`human_airway.rs:1724–1749` |
| E | viscHiScale/Hz、jetVortex、动态 tract 参数 | 对剩余差距做条件化物理搜索。`human_voice.rs:1508–1515`，`human_airway.rs:1291–1342` |

这里提出的新增参数和指标属于实验建议，尚未改变现有配置、频带定义或损失函数。

---

### 3.10 优化器缺陷与改进

#### P1-10　配置向量化会丢失非搜索字段

`cfg_to_vec()` 只读取 `self.items`，`vec_to_cfg()` 从空 profile 和 `extra_v2` 重新构建配置。

见 `opt_cmaes_surrogate.py:122–137`。

若初始化配置中包含：

- `sonorantShadeScale`
- `foldOpenPhaseBias`
- `closureRebound`
- `viscHiScale`
- `jetVortex`
- 其他未搜索字段

它们不会自动被保留。即便是 `srcDriftFix`，也依赖额外传入 `--v3-fixes`。见 `opt_cmaes_surrogate.py:555–586`。

**建议** 保存完整冻结基线，向量只覆盖本轮指定字段，输出同时保存完整渲染配置和向量 schema。

#### P1-11　代理目标函数与真实目标函数不一致

真实目标：

\[
J = primary
-6\max(0,WER-cap)
+0.30\max(0,cap-WER)
-3\max(0,MPD_{floor}-MPD)
\]

最后一项仅在相应 GAN 条件满足时生效。见 `opt_cmaes_surrogate.py:151–164`。

代理网络仅输出两个值，primary 和 WER。未学习 MPD 约束。见 `opt_cmaes_surrogate.py:184–196,214–220,255–274`。

进一步存在：

- 优化提案时使用 `−.35σ`，最终排序使用 `−.25σ`。
- WER 只提供均值，没有使用其预测不确定性。
- `wer_cap` 属于软惩罚，允许超限候选成为最佳。
- `perceptual_gan` 没有在同一候选选择逻辑中计算 UV2 非退化约束。

见 `opt_cmaes_surrogate.py:260–274,413–460,627–662`。

建议增加 MPD 辅助预测头和约束可行性判定，并单独保留多目标 Pareto 前沿。

#### P1-12　GAN refresh 后 MPD 门槛失效

当前流程：

1. 在初始判别器下计算 `mpd_floor=stock_mpd−.025`。
2. 用最多 12 个精英参数渲染 hard fake。
3. 微调判别器。
4. 加载新判别器。
5. 只重新评测 `x0`。
6. CMA-ES 继续使用旧 MPD floor。

见 `opt_cmaes_surrogate.py:691–693,753–786,799–804`。

新判别器的原始 logit 分布没有理由保持旧标度。应在 refresh 后用同一组冻结锚点重新评分，重新生成该版本的 MPD 门槛，并将两阶段比较结果分开报告。

#### P1-13　舍入导致候选和记录向量不完全一致

实际配置由未舍入的向量解码成五位小数，历史向量又独立保存为五位小数。随后 `x0` 和 hard fake 从历史向量重建。

见 `opt_cmaes_surrogate.py:132–137,405–409,635,751–766`。

对 thermalHz 等跨度数千的参数，归一化向量舍入后再解码会产生额外偏移。

建议精英复评、刷新和恢复优先复用实际渲染过的 `cfg`，保留原精度向量。

#### P1-14　历史目录不是可靠恢复点

`history.jsonl` 以 append 模式写入，但重新启动会重建内存中的 `X_list`、best 和 CMA 状态，未见对应加载恢复逻辑。见 `opt_cmaes_surrogate.py:543–547,599–605,627–640,789–805`。

已有 `atomic_json()` 可复用，见 `opt_cmaes_surrogate.py:140–149`。建议保存运行契约、搜索 schema、随机状态、CMA 状态、判别器版本及精确候选配置。

---

### 3.11 性能热点

当前实现已有 CPU 渲染与 GPU 评分双缓冲、共享 WavLM 模型、GAN 复用 24 kHz 音频等有效设计，应保留。见 `opt_cmaes_surrogate.py:329–333,366–396,589–592`。

以下按确定存在的额外工作排序，未进行墙钟性能测试。

| 优先级 | 热点 | 推荐处理 | 证据 |
|---|---|---|---|
| 高 | 主评分器读 WAV 一次，Whisper 又重新读取同一个文件 | 单次读取保留原始波形，分别执行现有两条不同的归一化及采样率转换 | `perceptual_scorer.py:224–231,295–302,334–338` |
| 高 | DiffAugment 对每个样本执行 `.item()` 和 `torch.roll()` | 使用批量索引旋转，保持现有增益和位移分布 | `gan_discriminator.py:124–130` |
| 高 | 每个训练 step 分开调用真实和假样本的 WavLM | 冻结的 WavLM 输入合批后拆分，保留判别头训练语义 | `gan_discriminator.py:786–790` |
| 高 | 每轮代理优化求 z 梯度时，模型参数仍参与梯度计算 | 代理训练后冻结模型参数，只保留输入梯度 | `opt_cmaes_surrogate.py:238–239,252–266` |
| 中 | 每 64 个输出采样扫描全部 `src_spans` | 使用按时间排序的游标、活动区间和前后元音状态 | `human_voice.rs:2656–2697` |
| 中 | 同一控制周期重复扫描口腔最小截面 | 复用同一几何状态下的最小面积摘要，保留对零面积的不同处理 | `human_voice.rs:1580–1586,2595–2604`，`human_airway.rs:1447–1453,1579–1584` |
| 中 | telemetry 已关闭，仍每控制周期维护 `flow_sm` | 对无需 telemetry 的专用路径跳过；仅在确认诊断接口兼容后采用 | `render.rs:1551`，`human_voice.rs:2798–2804,2850,2902` |
| 中 | `SpokenPropagation` 混合区间每采样访问 60 taps | 优化索引、固定核及循环指令，保留原始反射定义 | `human_voice.rs:517–525` |
| 中 | `apply_voice_profile` 声称无分配，但 `clamped()` 会克隆 name 和 phoneShift | 物理标量与 planner 元数据分离，减少重复清洗 | `human_voice.rs:1875–1883`，`profile.rs:82–100` |
| 中 | V4 生成把全部计划持续加入 daemon 的 HashMap | 每批完成且确认 WAV 已消费后释放对应缓存 | `prepare_gan_v4_data.py:262–305`，`render.rs:1228,1257–1261,1441` |
| 中 | Python daemon stderr 使用 PIPE，常规运行期间没有持续消费，stdout 等待无超时 | 持续消费 stderr、增加有界请求超时和明确错误响应 | `eval_harness.py:203–233` |
| 中 | 多个设备初始化路径可静默切换 CPU | 显式报告并拒绝未授权的 CUDA→CPU 回退 | `gan_discriminator.py:343,688,751,881`，`perceptual_scorer.py:112,144–155` |

默认搜索预算为每个性别 192 个初始化样本、10×16 个代理提案和 30×16 个 CMA 候选，共 **832 个搜索候选**，再加默认两个 anchor。当前每个性别固定 8 句，意味着默认至少 6,672 次候选句渲染，另计可选刷新等操作。见 `opt_cmaes_surrogate.py:531–551,684,700–729,734–746,789–804`。

因此应首先消除错误目标、无效维度和重复输入处理，再考虑扩大搜索预算。

---

## 四、GAN 训练充分性评估与建模、管线精进方案

### 4.1 当前 GAN 能否证明物理引擎已经接近真人

**不能。当前判别器已有足够能力区分历史训练分布中的真人和物理合成音。但现有证据尚不足以证明它能稳定排序新引擎产生的高质量候选。**

仓库历史结果如下：

| 判别器 | 参数量 | 验证 AUROC | 其他结果 |
|---|---:|---:|---|
| 初始版本 | 1,420,664 | .97156 | 已有基础区分能力 |
| V2 | 1,420,664 | .99422 | MPD gap .215，MRD gap 2.4856 |
| V3 | 2,724,697 | .99625 | MPD AUC .76875，MRD .93453，SSL **1.0** |

见 `runs/Track4_gan/report.json:2–5`，`report_v2.json:2–9`，`report_v3.json:2–28`。

与此同时，已有 held16 记录：

| 配置 | disc_v3 z_gan ↑ | UV2 ↑ | WER ↓ |
|---|---:|---:|---:|
| B0 | −.794 | 2.7932 | 5.83% |
| Iter1 | −1.067 | 3.0197 | 5.42% |
| Iter2_v2gan | −.116 | 2.7103 | 3.33% |
| Iter3_v3ssl | +.118 | 2.5948 | 5.42% |
| B_ref | +.439 | 3.4947 | .42% |

见 `EXPERIMENT_LEDGER.md:9–14`。

Iter3 的判别器分数明显提高，UV2 和 WER 相对 Iter2 出现回退。该记录可以证明指标排序不一致，尚不能单独证明具体哪一个模型已经过拟合。

---

### 4.2 数据规模与构造充分性

#### V4 的目标规模

| 域 | split | 最大条数 |
|---|---|---:|
| LibriTTS-R train-clean-100 | train | 1900 |
| 原始 LibriTTS train-clean-100 | train | 1900 |
| LJSpeech | train | 300 |
| 原始 LibriTTS test-clean | val | 200 |
| LibriTTS-R dev-clean | val | 200 |
| **合计** | | **4500** |

见 `prepare_gan_v4_data.py:329–352`。

训练上限 4100 对，验证上限 400 对。真实音频要求文本长度 18–150、时长 2–8 秒，见 `prepare_gan_v4_data.py:48–59`。

若全部达到目标数量，训练真实音频总时长的理论区间约为 2.28–9.11 小时。实际时长、域分布和说话人数需要由产出 manifest 证明。

当前审计范围内没有经核验的 V4 完成 manifest、训练曲线和最终验证报告。因此不能将计划中的 4500 条表述为本次已确认完成的数据量。`EXPERIMENT_LEDGER.md:42–43` 仅记录了该管线的计划及当时状态。

#### P0-04　跨域说话人隔离断言无效

数据中 speaker 的构造为：

```python
"speaker": f"{domain}:{spk}"
```

见 `prepare_gan_v4_data.py:198–207`。

最终断言直接比较这些带 domain 前缀的字符串。见 `prepare_gan_v4_data.py:357–359`。

例如：

```text
librittsr_train100:123
libritts_orig_test_clean:123
```

即使实际是同一说话人，这两个字符串也天然不相等。

此外，两个 train100 域会各自排序并独立取前半、后半；只有两个归档中的原始 speaker 集合及顺序匹配，才能由该方法保证互斥。见 `prepare_gan_v4_data.py:127–134,329–337`。

**这是隔离检查的确定性逻辑缺陷。是否实际发生泄漏尚未证实。**

建议保留：

- canonical speaker ID。
- domain ID。
- 原始 utterance ID。
- restored/original 对应关系。

用 canonical ID 分别检查 train/val、两个 train100 域，以及相同语句的重复来源。

#### P1-15　V4 数据允许不完整地“成功”

归档不存在时返回空列表。dev-clean 不存在时跳过。最终只要求 `len(rows)>0`。

见 `prepare_gan_v4_data.py:116–118,143–145,348–354`。

这意味着脚本可在只存在少量域的情况下写出正式 manifest；`--skip-fakes` 同样会写 `manifest_f0.json`，而训练器直接要求 `fake_wav`。见 `prepare_gan_v4_data.py:319,361–365`，`gan_discriminator.py:741–746`。

建议区分真实音频准备清单和完整配对清单，记录每域实际条数、解析失败数、缺失归档及配对完整性。

#### P1-16　V4 标注的 `rand56_frontier` 实际只扰动 20 个键

`_perturb_from_anchor()` 逐项统计如下：

| 类别 | 实际键数 |
|---|---:|
| profile | 11 |
| V2 | 9 |
| 总计 | **20** |

见 `prepare_gan_v4_data.py:212–238`。

因此它基于 56D anchor，但仅随机扰动其中 20 个坐标。未覆盖的维度包括 `oqDelta`、`subglottalCouple`、`glottalReturnAsym`、多个声道长宽参数和高 F0 控制。

建议由统一的参数 schema 生成随机扰动配置，同时持久化每条样本的实际配置，避免名称与真实覆盖范围不一致。

#### P1-17　Iter3 缺失时，两个 fake bucket 重复

当前 fake 采样分布：

| 模式 | 概率 |
|---|---:|
| B0 | 20% |
| Iter1 | 15% |
| Iter2 | 20% |
| Iter3 | 25% |
| 扰动 frontier | 20% |

见 `prepare_gan_v4_data.py:268–292`。

`--iter3-config` 默认是 None。加载不到 Iter3 时使用 Iter2 代替，仍然把该批记录为 `iter3_frontier`。见 `prepare_gan_v4_data.py:253–256,283–290,316`。

在默认配置下，固定 Iter2 实际概率变成 **45%**，扰动样本的两种 anchor 也相同。

另有命名风险，`b0_stock` 仍安装 `srcDriftFix=1.0`，所以它代表带漂移修复的新基线。见 `prepare_gan_v4_data.py:272–278`，`gan_discriminator.py:46`。

#### P1-18　所谓 F0 匹配实际仅匹配了二元 body

真实音频通过自相关估算中位 F0：

- 40 ms 窗、20 ms hop。
- 70–380 Hz 搜索。
- 相关峰至少 .42。
- 少于三个有效帧回退到 150 Hz。

见 `gan_discriminator.py:75–109`。

V4 使用 165 Hz 阈值分类。随后 fake plan 仅传 `body`，没有传 `real_f0_hz`。见 `prepare_gan_v4_data.py:197–207,265–266`。

所以：

- 165 Hz 两侧存在离散类别切换。
- 估计失败默认落入男性组。
- 同一组内的连续 F0 分布没有对齐。
- 即使文本一致，真实说话人和生成音的实际 F0、时长、停顿仍有潜在分布差异。

建议记录有效帧比例、中位 F0 置信度、真实与假样本的渲染后 F0 分布，并将其作为检查判别器捷径的分层维度。

---

### 4.3 判别器容量与结构审计

#### MPD

`gan_discriminator.py:133–153,213–227`。

- period 为 `[2,3,5,7,11]`。
- 每条支路通道 `[1,16,32,64,128,128]`。
- 五层卷积，前四层 stride=3。
- spectral normalization。
- 最终全局均值产生单个 logit。

按卷积参数计算，五条支路合计 **682,565** 个可训练参数。

#### MRD

`gan_discriminator.py:156–190,218–227`。

| 分辨率 | FFT | hop |
|---|---:|---:|
| 短窗 | 512 | 128 |
| 中窗 | 1024 | 256 |
| 长窗 | 2048 | 512 |

V2 输入为 log magnitude、magnitude^0.3。V3 再加入归一化复数实部和虚部。

V2 MRD 约 738,099 参数，V3 MRD 约 738,963 参数。频率和时间维通过连续 stride=2 下采样，最终对整张输出图取均值。

#### SSL 头

`gan_discriminator.py:193–210,230–268`。

- 冻结 WavLM Base Plus 前七层。
- L1–3 均值与 L5–7 均值拼接。
- 1536 维输入。
- 通道 `1536→256→128→64→1`。
- 前后卷积均使用谱归一化。
- 末端时间均值池化。

SSL 可训练头约 **1,303,169** 个参数，占 V3 可训练参数的约 47.8%。

| 头 | 参数量 | V3 参数占比 |
|---|---:|---:|
| MPD | 682,565 | 25.1% |
| Complex MRD | 738,963 | 27.1% |
| SSL | 1,303,169 | 47.8% |
| 总计 | **2,724,697** | 100% |

这一计算与 `report_v3.json:27` 完全一致。

**容量判断**

V3 已具有较高的传统真假分类能力。现阶段没有源码和历史数据证据支持优先扩大整个网络。应优先验证其对新引擎、不同采集域、女性高 F0 和局部物理缺陷的排序能力。

另外，`prepare_gan_v4_data.py:17` 明确要求使用 `--v3-arch`，`gan_discriminator.py:748–753` 实际只选择 V2 或 V3。**当前 V4 是新版数据训练方案，源码尚未定义独立的 V4 网络结构。**

---

### 4.4 采样率和可观测频带的根本限制

| 评分模块 | 采样率 | 可直接观察的最高频率 |
|---|---:|---:|
| 实际引擎输出 | 48 kHz | 24 kHz |
| MPD | 24 kHz | 12 kHz |
| MRD | 24 kHz | 12 kHz |
| SSL WavLM | 16 kHz | 8 kHz |
| Perceptual MR-STFT | 24 kHz | 12 kHz |
| Perceptual Mel | 24 kHz | 上限 11.5 kHz |
| Perceptual LTAS | 24 kHz | 上限 12 kHz |

见 `eval_harness.py:190–201`，`gan_discriminator.py:41–45,63–67,256–268`，`perceptual_scorer.py:36–39,126–129`。

**这造成明确的优化盲区。** 用户重点关心的 8–16 kHz 中，12–16 kHz 不进入目前 GAN 和感知谱损失的直接测量范围。

同时，主损失包含：

\[
2.5L_{\rm WavLM-low}
+1.5L_{\rm WavLM-mid}
+0.6L_{\rm MRSTFT}
+0.4(L_{\rm Mel}+L_{\rm LTAS})
+0.3L_{\rm P2V}
\]

`perceptual_scorer.py:273–282`。

其中没有显式 SFM，也没有独立的 1–3.5 kHz 和 12–16 kHz 项。

**最高 ROI 建议** 首先增加离线 48 kHz 原始波形诊断，复用已有 acoustic_stats 的活动帧语义，独立报告：

- 1–3.5 kHz。
- 3.5–8 kHz。
- 8–12 kHz。
- 12–16 kHz。
- SFM 0.5–4 kHz。
- 声门闭合及高 F0 分层统计。

现有 `eval_harness.py:121–176` 已提供基础实现。确认指标与听感的关系后，再决定是否修改正式优化目标。

若未来增加离线高频判别头，必须确保真实参考数据具有相应的原生带宽，不能通过把 24 kHz 数据上采样到 48 kHz 获得真实 12–16 kHz 监督。

---

### 4.5 训练、验证、优化评分存在三种裁剪协议

| 阶段 | 实际处理 | 证据 |
|---|---|---|
| 训练 | 1.5 秒随机裁剪，短音频循环重复 | `gan_discriminator.py:289–302` |
| 验证及校准 | 每个列表前 80 条，每条仅中心 1.5 秒 | `gan_discriminator.py:449–457` |
| 优化器 | 默认开头、中间、结尾三个窗口 | `gan_discriminator.py:324–336,364–370`，`opt_cmaes_surrogate.py:332–333` |
| 训练后 arm 报告 | 50% overlap 全覆盖窗口 | `gan_discriminator.py:328–333,841–845` |

#### P0-05　验证域遗漏

V4 先 append 最多 200 条 original test-clean，再 append 最多 200 条 restored dev-clean。见 `prepare_gan_v4_data.py:344–352`。

验证器读取 `paths[:80]`。见 `gan_discriminator.py:449–457`。

因此，当第一域至少有 80 条时：

- 原始 test-clean 仅前 80 条参与。
- restored dev-clean **零条参与**。
- 同一批数据又同时用于计算 `cal_stats` 和最终 AUROC。

如果验证集达到设计的 400 对，实际每次只检查其中 20%。

**建议优先修复这一点，再解释 V4 的 AUROC。**

此外，三点裁剪对较长波形存在未覆盖区间；恰好 1.5 秒的音频会产生三个完全相同的窗口。全覆盖版本虽然覆盖完整波形，但重叠窗口均值也会形成时间权重差异。见 `gan_discriminator.py:324–336,392–402`。

建议将训练随机裁剪、快速候选筛选、最终校准和正式排名定义为明确的四种用途，并在最终校准和正式排名中使用同一种聚合协议。

---

### 4.6 头权重、校准与 reward hacking

#### 训练损失

| 架构 | 当前损失 |
|---|---|
| V2 默认 | 对 MPD+MRD 合并 logit 应用 hinge |
| V2 split-head | 两个独立 hinge 后取平均 |
| V3 | 无条件三个独立 hinge 后等权平均 |

`gan_discriminator.py:784–807`。

V3 即使没有传 `--split-head-loss`，仍使用分头训练。

#### 打分阶段有三套不同的标度

1. 原始 `gan_avg` 取三个 raw logit 的均值。
2. `z_gan` 取三个标准化 logit 的均值。
3. 优化器开启 `--gan-zscore` 后，使用每头独立的有界 tanh 聚合。

见 `gan_discriminator.py:357–361,392–429`，`opt_cmaes_surrogate.py:424–454`。

有界目标为：

\[
G_b =
\frac{
1.5\tanh(z_{MPD}/1.5)
+1.5\tanh(z_{MRD}/1.5)
+2.5\tanh(z_{SSL}/2.5)}{3}
\]

当前默认 `--gan-weight=.18`，而 `--gan-zscore` 属于可选参数，默认关闭。见 `opt_cmaes_surrogate.py:514–523`。

**因此只指定 `--objective perceptual_gan` 并不会自动获得现有有界保护。**

#### 实际标度差异

V3 校准记录：

| 头 | 均值 | 标准差 | 验证 AUC |
|---|---:|---:|---:|
| MPD | −.49769 | .17366 | .76875 |
| MRD | +.41727 | .57987 | .93453 |
| SSL | −.04697 | 2.06609 | 1.00000 |

`report_v3.json:4–24`。

SSL 的 raw 标准差约为 MPD 的 11.9 倍。直接对三个 raw logit 等权求平均，实际变化幅度将主要受高方差头影响。

标准化之后，MPD 又可能通过优化器找到极高 z 值。

Iter3 女声已有记录：

| 集合 | z_mpd | z_mrd | z_ssl | z_gan |
|---|---:|---:|---:|---:|
| dev16 | +2.2026 | +.2074 | −.8736 | +.5121 |
| held16 | +2.0341 | −.0177 | −.8538 | +.3875 |

`runs/RouteA_Iter3_v3ssl/disc_v3.json:28–36,256–264`。

女声 held16 的综合正分由 MPD 的高分支撑，SSL 仍为明显负值。历史 UV2 同期从 Iter2 的 2.4841 降到 2.2440。

这是明确的代理指标失衡证据。

#### 另外四个校准缺陷

| 问题 | 证据 |
|---|---|
| 无 `cal_stats` 时 `_z()` 直接返回 raw logit，开启 zscore 也可能得到未经标准化的数据 | `gan_discriminator.py:357–361` |
| 校准与验证使用同一批真实和假样本 | `gan_discriminator.py:474–494` |
| 验证计算使用直接标准差，实际 scorer 则设置 `.1` 标准差下限 | `gan_discriminator.py:357–361,476–489` |
| `gan_prob` 在 V3 使用 sigmoid(z_gan)，V2 使用 sigmoid(raw sum)，没有概率校准训练 | `gan_discriminator.py:401–414,417–429` |

另外，`_auroc()` 对相同分数没有使用平均秩，且真实样本先进入稳定排序。极端情况下所有分数完全相同，函数会给出 0，正确的并列处理应得到 .5。见 `gan_discriminator.py:314–321`。

**推荐方案**

- 独立 calibration split。
- 每个模型版本重新记录各头均值、尺度和真实/假样本分布。
- 明确区分 raw、z、bounded 三类指标。
- 缺少校准数据时拒绝启用标准化目标。
- 以独立验证样本上的候选排序一致性确定头权重。
- 保存每个头的非退化检查和完整原始分数。

这些操作全部属于离线训练和评测，不进入发声管线。

---

### 4.7 DiffAugment 与正则化

#### 当前增强操作

| 阶段 | 增强 | 证据 |
|---|---|---|
| Dataset | 随机增益 ±3 dB | `gan_discriminator.py:299–302` |
| Dataset | 高斯噪声标准差 `1e-4` | 同上 |
| DiffAugment | 再次随机增益 ±3 dB | `gan_discriminator.py:117–118` |
| DiffAugment | `y + alpha × diff(y)`，alpha ∈ `[−.12,.12]` | `gan_discriminator.py:120–122` |
| DiffAugment | ±160 样本循环移位，约 ±6.67 ms | `gan_discriminator.py:124–130` |
| 两阶段 | 各自执行 `[-1,1]` 裁切 | `gan_discriminator.py:130,302` |

主要审计结果：

1. 两次增益叠加的理论范围为 ±6 dB，分布由两个独立均匀变量叠加形成。
2. 注释称为 `1-pole tilt EQ`，实际实现 `y[n]+α(y[n]−y[n−1])` 是两抽头 FIR。
3. 循环移位会将窗口头尾拼接，应检查判别器是否利用该边界。
4. 实际训练默认关闭 DiffAugment，需传 `--diff-aug`。对抗刷新则强制启用。见 `gan_discriminator.py:702,778–779,953`。

建议保留轻量的对称增强，优先做增益、噪声、频谱倾斜、移位四项的独立消融。不同采集域增强应先验证不会掩盖待检测的物理缺陷。

#### R1 正则化

- 默认为 `.01`。
- 每八步计算一次。
- 实际系数为 `.5×r1_weight`，未乘间隔八。
- V3 只对 `dr_m+dr_r` 计算输入梯度。
- SSL 特征提取在 `no_grad` 中完成。

见 `gan_discriminator.py:255–268,781–797,955`。

若原意是保持每步 `.01` 的期望正则强度，当前 lazy R1 的平均贡献仅为该定义的八分之一。若原意就是每八步使用 `.01`，则实现符合这种定义。

建议先明确系数语义，再比较不同正则强度。SSL 头可评估独立的特征空间正则及 dropout，不必训练或修改冻结 WavLM。

---

### 4.8 Epoch、LR、batch 和训练充分性

#### 当前默认训练参数

| 参数 | 正式训练 | 对抗刷新 |
|---|---:|---:|
| epochs | 24 | 3 |
| batch_size | 16 对 | 16 对 |
| LR | 3e−4 | 5e−5 |
| 优化器 | AdamW | AdamW |
| betas | .5 / .9 | .5 / .9 |
| weight decay | 1e−4 | 1e−4 |
| grad clip | 5 | 5 |
| R1 | .01，每 8 步 | .01，每 8 步 |
| DataLoader workers | 4 | 2 |
| drop_last | true | true |
| 验证 | 每 2 epoch 及最后一次 | 结束时一次 |
| checkpoint | 最终 epoch | 最终 epoch |

见 `gan_discriminator.py:664–675,695–735,760–836,944–959`。

#### V4 目标规模下的有效训练量

若真实训练集为 4100 对：

\[
\lfloor4100/16\rfloor=256\ steps/epoch
\]

| 项目 | 数量 |
|---|---:|
| 24 epoch 总优化步 | 6,144 |
| 每个 epoch 实际样本对 | 4,096 |
| 全程抽取样本对 | 98,304 |
| R1 调用次数 | 768 |
| 每个类别累计裁剪时长 | 40.96 小时 |

计算依据 `gan_discriminator.py:43,284,761,772–781,957–959`。

40.96 小时包含重复抽取，不代表有同等时长的独立语音。

**训练充分性判断**

- 6,144 步可以作为完整 V3 架构的首轮训练预算。
- 固定 24 epoch 是否最优，现有代码和报告无法证明。
- 训练器没有保存最佳验证 checkpoint，也没有学习率调度、独立早停依据和完整分头训练曲线。
- 最终报告缺少正式训练所用 epochs、LR、batch、随机种子、实际训练数据规模和引擎版本等完整信息。

见 `gan_discriminator.py:760–836,859–876`。

优先建议沿用现有基线，记录每两轮的分层验证与最佳 checkpoint。观察验证排序曲线后再决定是否增加 epoch、改变 LR 或扩大 batch。

---

### 4.9 对抗刷新存在窄分布重复学习风险

当前优化器只使用每个性别 8 条 dev16 音频，选取最多 12 个精英向量生成 hard fake。

`opt_cmaes_surrogate.py:549–551,756–778`。

因此每个性别最多产生：

\[
12\times8=96
\]

条 hard fake，文本仍只有 8 条。

训练中只要存在 hard fake，每次取假样本有 50% 概率从这批数据随机抽取。见 `gan_discriminator.py:304–311`。

在 4100 对规模、3 个 refresh epoch 下，期望抽取：

\[
3\times4096\times0.5=6144
\]

次 hard fake。如果恰好有 96 条，平均每条被抽取约 **64 次**。

此外：

- `--gan-data-dir` 默认仍指向旧 `gan_data`。`opt_cmaes_surrogate.py:524`。
- V4 数据生成默认写入 `gan_data_v4`。`prepare_gan_v4_data.py:312`。
- refresh 只从传入数据目录读取 `manifest_f0.json` 或 `manifest.json`，没有自动继承原 checkpoint 的训练语料契约。`gan_discriminator.py:676–684`。

这意味着使用 V4 checkpoint 并不自动保证 refresh 也使用 V4 数据。

**建议** 将 hard fake 扩展到独立的训练文本集，保留 dev16 的候选行为用于筛选和诊断，避免让判别器反复学习极少量优化文本。刷新时保留历史假样本、当前引擎基线及多个质量阶段，单独验证新引擎候选排序能力。

---

### 4.10 GAN 建模与管线改进，按 ROI 排序

| 排名 | 优先级 | 建议 | 原因与证据 |
|---:|---|---|---|
| 1 | P0 | 修复 canonical speaker 隔离和前 80 条验证截断 | 当前多域验证无法覆盖设计范围。`prepare_gan_v4_data.py:202,344–359`，`gan_discriminator.py:451` |
| 2 | P0 | 建立路线 A 专用 daemon，剥离 cavity 权重解析和执行入口 | 已有 `from_bytes_without_cavity` 可复用。`conformer.rs:464–468` |
| 3 | P1 | 让优化候选、校准和最终排名使用一致的评分契约 | 当前三种裁剪方式不同。`gan_discriminator.py:324–336,449–457,845` |
| 4 | P1 | 增加离线 48 kHz 原始频带及 SFM 诊断 | 当前 12–16 kHz 缺失直接监督。`gan_discriminator.py:41–45`，`perceptual_scorer.py:36–39` |
| 5 | P1 | 修复 refresh 后 MPD floor，保存每个判别器版本自己的锚点和校准 | 旧门槛直接用于新模型。`opt_cmaes_surrogate.py:691–693,780–803` |
| 6 | P1 | 更换 hard fake 文本来源及覆盖范围 | 当前最多 96 条、8 个文本和 50% 重采样。`opt_cmaes_surrogate.py:549–551,756–766`，`gan_discriminator.py:307` |
| 7 | P1 | 保留完整冻结物理配置，统一训练、搜索与评测的引擎版本 | 非搜索字段会被丢弃，默认二进制路径也不同。`opt_cmaes_surrogate.py:122–137,527`，`prepare_gan_v4_data.py:315` |
| 8 | P1 | 增加 SSL、MPD、MRD 的独立验证和真实候选排序检查 | 历史 MPD 高分掩盖 SSL 低分。`disc_v3.json:256–264` |
| 9 | P1 | 扩大新物理机制产生的 fake 多样性 | 当前随机分支仅扰动 20 个字段。`prepare_gan_v4_data.py:212–238` |
| 10 | P2 | 保存最佳 checkpoint、完整训练曲线、采样种子和数据版本 | 当前只保存最终模型及部分统计。`gan_discriminator.py:815–876` |
| 11 | P2 | 改善 SSL 24→16 kHz 重采样与增强一致性 | GAN 使用 linear interpolate，主评分器使用 soxr。`gan_discriminator.py:256–264`，`perceptual_scorer.py:86–90` |
| 12 | P2 | 再评估多尺度局部评分、频带专用 MRD 和独立高频头 | 当前各头最终大范围平均，局部失真可能被稀释。`gan_discriminator.py:153,180,210,224–227` |

### 4.11 引擎升级后是否需要重训 GAN

**建议采用版本化判别器和独立泛化检查。**

| 变化 | 推荐处理 |
|---|---|
| 纯性能调整，已有相同输出证据 | 复用原判别器 |
| 现有参数范围内小幅调整 | 先验证旧判别器的排序、分头分布及可利用捷径 |
| 新增 RLC 连续控制、闭合模型、射流及高频损耗 | 生成对应新引擎的互斥假样本集，比较旧 D 和刷新 D |
| 真实数据从旧单域扩充到 V4 多域 | 建议形成独立的新训练版本，重新做隔离、校准及验证 |
| 物理引擎进入旧 D 高频失效或饱和区域 | 用新旧引擎 replay 数据重新训练或微调，再校准 |
| 判别器架构改变 | 全部候选锚点按新评分契约重新计算，保留旧版结果 |

建议依据是现有判别器的高验证 AUROC、明显不平衡的分头能力，以及 Iter3 的实际指标背离。见 `report_v3.json:4–27`，`EXPERIMENT_LEDGER.md:19–26`。

未来正式评估建议分离四种数据角色：判别器训练、判别器校准、优化开发、最终独立验收。后续优化继续限制在开发集，已有 held16 结果仅作为审计证据使用。

---

**最终判断**

当前路线 A 最值得优先解决的三条主线是：

1. **恢复可靠的物理参数契约。** 修复女声默认传播覆盖、Iter1 anchor 偏差、V2 静默吞参和非搜索字段丢失。`human_voice.rs:1372–1405,1490–1496`，`opt_cmaes_surrogate.py:122–137`。
2. **定位女声实际声学损失。** 优先拆分 RLC、sonorant shade、OQ 闭合与女性专属接触展宽，再独立检查高频传播和齿擦音。`human_airway.rs:1475–1523,1679–1749`，`human_voice.rs:2584–2707`。
3. **修正 GAN 的验证和优化反馈。** 先解决跨域隔离、校准截断、12–16 kHz 盲区和 refresh 标度变化，再决定增加数据、扩大容量或延长训练。`gan_discriminator.py:449–502,664–735`，`prepare_gan_v4_data.py:344–359`。

上述方案均可保持 **`disable_cavity=true`，发声及发声后零神经网络、零文本后处理**。本次审计没有改变任何现有实现或实验语义。