<div align="center">

[English](README.md) · **简体中文**

# Universal Throat · 拟声鸟 v2 (MockingBird v2)

### *别人在预测 Token，我们直接模拟舌头与声道。*

**[babysor/MockingBird](https://github.com/babysor/MockingBird)（36k+ ⭐）官方 v2 重生之作** — 基于 **Rust、WASM SIMD128 与 WebGPU** 构建的第一性原理物理声道引擎：支持中文、英文、日文与 IPA 说话、5 种情绪表达、纯物理唱歌、Beatbox、**浏览器端 5 秒零后端声音克隆（压缩为 ~700 字节 `.voice.json`，零 Python 服务器）**，并可在年龄、情绪与 **8 种纯物理动物物种**间自由变形。  
**零音频采样，浏览器 100% 离线运行。**

<br />

[![在线体验 3D Studio](https://img.shields.io/badge/在线体验_3D_Studio-零安装直玩-10b981?style=for-the-badge&logo=googlechrome&logoColor=white)](https://noizai.github.io/universal-throat/)
&nbsp;
[![圣诞演示片](https://img.shields.io/badge/圣诞演示片-Silent_Night-dc2626?style=for-the-badge&logo=youtube&logoColor=white)](#christmas-film)
&nbsp;
[![快速开始](https://img.shields.io/badge/快速开始-CLI_与_Web-1f2937?style=for-the-badge&logo=rust&logoColor=white)](#quick-start)
&nbsp;
[![REST API](https://img.shields.io/badge/REST_API-兼容_OpenAI-3b82f6?style=for-the-badge&logo=fastapi&logoColor=white)](#rest-api)

<br />

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Official UTMOSv2](https://img.shields.io/badge/UTMOSv2-3.693%20(Seed%203.636)-10b981.svg)](#benchmarks)
[![Seed-TTS-Eval EN](https://img.shields.io/badge/Seed--TTS--Eval%20EN%20WER-2.41%25%20(2.09%25%20norm)-10b981.svg)](#benchmarks)
[![Audio Thread](https://img.shields.io/badge/Audio%20Thread-0%20Alloc%20%7C%2016--96%20kHz-3b82f6.svg)](#benchmarks)

</div>

---

> **致谢：** 特别感谢开源项目 **[CHIMERA](https://github.com/jamesondh/chimera-vocal-synth)**（Jameson Hodge）在物理声道建模方向带来的核心灵感与开源基础。

<a id="christmas-film"></a>
## 🎄 观看演示片：*Silent Night*（圣诞特别版）

https://github.com/user-attachments/assets/0dcaf5da-1e54-4163-acec-140ee6b653b7

<sub>*零录音人声 —— 100% 由 Universal Throat 合成。* · <a href="https://x.com/WeijiaChen79758/status/2134982317227852194">在 X 上观看与分享 →</a> · <a href="https://noizai.github.io/universal-throat/">打开在线 3D Studio →</a></sub>

---

<a id="mockingbird-v2"></a>
## 致 MockingBird 老用户：从 v1（2021）到 v2（2026）

2021 年，**[MockingBird](https://github.com/babysor/MockingBird)** 把“5 秒克隆中文声音”带给了 36k+ 开发者，但旧版 SV2TTS（PyTorch 1.9 + Tacotron2 + WaveRNN/HiFi-GAN）早已受限于陈旧依赖、环境地狱与黑盒声码器天花板，因此停止了常规维护。

五年后的今天，我们没有给旧代码打补丁，而是用全新的底层范式重启了“拟声鸟”——不再靠黑盒神经网络堆砌波形，而是用第一性原理直接造出一个**真实发声器官**（连同**鸣禽双声道鸣管 Syrinx**）。打开网页就能零安装完成 **WebGPU 声音克隆**，把你的声道几何压成 **700 字节的 `.voice.json`**，开口说中/英/日文、唱歌、Beatbox、甚至化身为鸣禽、海豹和大象。

| 对比维度 | MockingBird v1 (2021) | **MockingBird v2 · Universal Throat (2026)** |
| :--- | :--- | :--- |
| **底层架构** | PyTorch SV2TTS（GE2E + Tacotron2 + WaveRNN / HiFi-GAN） | 第一性原理 96–192 kHz FDTD 物理声道 + WebGPU 声学腔体 |
| **声音克隆** | 256 维黑盒说话人向量（d-vector） | **87 维 `.voice.json`（~700 B）** 物理声道参数 · **浏览器端 WebGPU 直跑**（INT8 ECAPA2） |
| **安装与运行** | 旧版 Python / PyTorch 1.9 / CUDA 环境地狱 | **浏览器打开即用**（100% 离线 WebGPU / WASM）· Rust CLI · FastAPI · CLAP / VST3 / AU |
| **模态与语言** | 仅限中文 TTS 与声音克隆 | 中 / 英 / 日 / 土 / 芬 & IPA 说话 · 5 种情绪 · 唱歌 · Beatbox · 3D CT 解剖 · **8 种纯物理动物** |
| **音质与体量** | 16–22 kHz 旧声码器、依赖庞大权重 | **48 kHz 录音棚空气感** · **音频线程 0 分配** · **英文离线总资源 54.6 MB** |

> **需要找回 2021 年旧版 SV2TTS 代码？** 完整历史已无损保留在 [`v1-legacy`](https://github.com/babysor/MockingBird/tree/v1-legacy) 分支：
>
> ```bash
> git clone -b v1-legacy https://github.com/babysor/MockingBird.git
> ```
>
> 当前活跃开发位于主仓 [`NoizAI/universal-throat`](https://github.com/NoizAI/universal-throat)，并自动同步至 [`babysor/MockingBird`](https://github.com/babysor/MockingBird) 的 `main` 分支。

---

## 为什么直接模拟器官？

现代 TTS 把语音当作波形或离散 Token 的统计分布，不仅依赖庞大的服务端算力，一旦遇到未见过音素、极端滑音或非人声道就会崩溃。**Universal Throat** 直接模拟**发声器官本身** —— 肺部、动态声门或鸣禽双声道鸣管、软组织声道壁、侧腔、舌头、下颌与双唇 —— 通过零堆内存分配的 **96–192 kHz 分支交错网格 FDTD 气道** 在实时中确定性求解。

| 模态 | 核心能力 |
| :--- | :--- |
| **说话（Speech）** | EN / ZH / JA / TR / FI 与任意 IPA · 5 种情绪（`0–150%` 强度）· 48 kHz WebGPU / WASM 离线运行 |
| **声音克隆（Voice Cloning）** | 5–15 秒音频 → **87 维 `.voice.json`（~700 B）** 物理声道解剖参数 —— **100% 浏览器端 WebGPU 运行**（INT8 ECAPA2，零 Python 服务器），另可选本地 24 kHz `CHCV8` 精调 |
| **唱歌（Singing）** | 歌词 + MIDI 旋律（EN / TR / FI / KO / JA / RU）· 100% 纯物理 FDTD（完全旁路声学腔体） |
| **Beatbox** | 底鼓、军鼓、踩镲、唇贝斯与内吸军鼓 —— 全部由真实闭塞与唇簧物理生成 |
| **3D Studio 与 DAW** | 暗色 `中文 / EN / 日本語` 3D CT 透明喉咙工作室、声龄（Vocal Age）滑块、Web MIDI、CLAP / VST3 / AU 插件 |
| **跨物种（Cross-Species）** | 连续 `BodyMix` 人声变形 + 8 种纯物理 FDTD 物种：鸣禽（songbird）、猫（cat）、鳄鱼（alligator）、大象（elephant）、狼（wolf）、牛蛙（bullfrog）、麋鹿（elk）与威德尔海豹（Weddell seal） |

---

<a id="quick-start"></a>
## 快速开始

**浏览器（零安装直玩）：** 直接打开在线交互式 3D 工作室 **[noizai.github.io/universal-throat](https://noizai.github.io/universal-throat/)**

**本地启动 3D Studio**（需要 Rust `wasm32-unknown-unknown` 与 [Bun](https://bun.sh)）：

```bash
bun install && bun run dev   # http://127.0.0.1:5317
bun run test                 # 68 个 Rust 测试套件 + 142 个 WASM/UI 测试
```

**原生 Rust CLI：**

```bash
cargo run --release -p chimera-cli -- render text "Every sound comes from air and geometry." --conformer --out speech.wav
cargo run --release -p chimera-cli -- render text "No samples. Just physics." --conformer --profile speaker.voice.json --out cloned.wav
cargo run --release -p chimera-cli -- render text "Pure physics." --out speech_raw.wav
```

<a id="rest-api"></a>
**兼容 OpenAI 格式的 REST API**（内置 Swagger 文档位于 `/docs`）：

```bash
cargo build --release -p chimera-cli
python3 tools/api-server/server.py --host 0.0.0.0 --port 8780
```

```bash
# 英文 TTS
curl -X POST http://127.0.0.1:8780/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Every sound comes from air and geometry.","voice":"fa","emotion":"happy","emotion_intensity":1.0}' \
  --output speech.wav

# 中文 TTS（自动启用 CHCL0003 CJK LoRA）
curl -X POST http://127.0.0.1:8780/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"每一个声音，都来自空气与几何。","voice":"zh_female","emotion":"happy","emotion_intensity":1.0}' \
  --output speech_zh.wav
```

<details>
<summary><strong>查看全部 API 端点、声音克隆与可选本地 GPU 服务</strong></summary>

<br />

FastAPI 服务（`tools/api-server/server.py`）会自动拉起持久化的 `chimera render daemon`，加载 `public/data/prosody-en.chcf.gz`（`CHCV0008` + `EMOF0001-Gold`）并自动发现 `public/data/cavity-cjk-lora.chcl.gz`（`CHCL0003` CJK LoRA）。

| 端点 | 说明 |
| :--- | :--- |
| `GET /health` | 查看引擎、Conformer（`CHCF0010` / `CHCV0008`）及声音克隆后端状态 |
| `GET /v1/voices` | 列出基础声道（`male`/`female`/`child`）、5 个精调预设、6 个英文录音棚克隆声线（`ml`/`mf`/`mh`/`fi`/`fa`/`fc`）、5 个中文预设（`zh_*`）、4 个日文预设（`ja_*`）及自定义克隆声线 |
| `POST /v1/audio/speech` | OpenAI 兼容 TTS（`EN`/`ZH`/`JA`/`TR`/`FI`/`IPA`、5 种情绪及 `emotion_intensity`、自定义 `.voice.json`、`wav`/`mp3`/`ogg`/`flac`） |
| `POST /v1/voices/clone` | 将 2–15 秒音频反演为 87 维 `.voice.json` 声道参数（可选原生 24 kHz `CHCV8` 适配），并注册可复用的 `voice_id` |
| `POST /v1/audio/sing` | 物理歌唱合成（歌词 + MIDI `[note, beats]` 音符序列） |
| `POST /v1/audio/beatbox` | 构音 Beatbox 合成（预设或自定义节奏记号） |
| `POST /v1/audio/creature` | 跨物种发声合成（`songbird`、`seal`、`alligator`、`elephant`、`wolf`、`cat`、`elk`、`frog`） |

```bash
# 纯物理声音克隆（2–15 秒参考音频 -> 700 B 声道参数 + voice_id）
curl -X POST http://127.0.0.1:8780/v1/voices/clone \
  -F "file=@reference.wav" -F "mode=fast" -F "name=my_voice"

# 诊断声道共振峰、带宽、鼻腔泄漏与基频
cargo run --release -p chimera-cli -- diagnose

# 压测实时 CPU 占用
cargo run --release -p chimera --example bench
```

- **声音克隆（浏览器端 WebGPU + 可选本地服务）**：Speak Studio 的 `+ Clone` 功能现已 **100% 在浏览器端通过 WebGPU 运行**（`voice-clone.chvc.gz`，INT8 ECAPA2 —— 无需启动 Python 服务器）。`tools/voice-clone/server.py`（`127.0.0.1:8767`）继续保留，供可选的原生 24 kHz `CHCV8` 说话人适配及服务端 `/v1/voices/clone` API 请求使用。
- **可选本地 GPU 韵律服务（`tools/prosody-server/`）**：可选启动中文（`zh_server.py` :8768）、日文（`ja_server.py` :8769）与英文 G384（`server.py` :8766）韵律服务；默认情况下，英文、中文与日文连读均使用 `public/data/prosody-en.chcf.gz` + `public/data/cavity-cjk-lora.chcl.gz` 在浏览器内 100% 离线完成。

</details>

---

<a id="benchmarks"></a>
## 基准评测

以下指标均在 48 kHz 生产环境 Rust 管线（`CHCF0002` + `ProsodyBrainV6` + `CHSM0001` + `flags & 64` `SemGate` + `CHCV0008` `soup_v3_v4s500` + `EMOF0001-Gold` + 原生 ZH/JA 声学腔体）上端到端测得，**训练全程严格 0.00 MOS/UTMOS/UTMOSv2 损失**，零评测集泄漏。

| 指标 | 结果 | 备注 |
| :--- | :---: | :--- |
| **EN 80 句确定性 `UTMOSv2` / WER** | **3.693** *（F 3.703 / M 3.683）* / **1.66%** | 较冲刺前 `+0.060`（真实录音棚 `ORACLE_24 = 3.827`）；`expr40 3.639 / 0.62% WER` |
| **官方 `Seed-TTS-Eval EN`（1,088 句）** | **2.413% WER** *（2.091% norm）* · **3.636 `UTMOSv2`** | `openai/whisper-large-v3`（男声 `2.23% / 1.85%`），**81.4%** 零错误 · `UTMOST 4.070 / eMOS 4.328` |
| **6 个英文克隆预设（`PRE6`，未见句 `VAL12`）** | **3.532 `UTMOSv2`** · **3.868 `UTMOST`** · **1.07% WER** | 18 句 `UTMOSv2` `+0.069`（`DEV6 3.548 / 3.873`；`FC 3.498 / 3.973`） |
| **ZH / JA `CHCL0003` 盲测对比 Plan A** | **16–0–0 全胜** · **1.30% 中文 CER** | 启用/关闭 LoRA 时英文 SHA-256 比特级一致 |
| **声音克隆（6 位录音棚说话人，未见句）** | **97.2% Top-1 ID** · `~700 B` | 对比默认 `30.6%` · `0.8103` WavLM-SV · `100%` 性别准确率 |
| **CSD 50 首唱歌（纯 FDTD）** | **0.557** *（0 漏音）* | 真人歌手基准：`0.00`（完全旁路腔体） |
| **实时引擎与资源体量** | **0 B 分配** · **英文总计 54.6 MB**（`< 60 MB`） | `16–96 kHz` 稳定 · `prosody-en.chcf.gz` **44.57 MB**（`q8`）+ `sem-en.chsm.gz` **8.14 MB** |

<details>
<summary><strong>展开完整基准测试表与工程保证</strong></summary>

<br />

### 1. 英文口语质量、Seed-TTS-Eval EN、克隆预设与 CJK

| 测试集 | 指标 | 此前版本（`CHCV0002` / 冲刺前） | **当前版本（`CHSM0001` + `ProsodyBrainV6` + `CHCV0008` `soup_v3_v4s500`）** | 备注 |
| :--- | :--- | :---: | :---: | :--- |
| **80 句英文（`sentences.tsv`）** | 确定性 **`UTMOSv2`**（ALL80 / F40 / M40 / Held） | `3.6329` *（冲刺前）* | **3.6928 / 3.7029 / 3.6827 / 3.6472** | **`+0.0599`**（真实录音棚 `ORACLE_24 = 3.8274`）；`UTMOST 4.1868`（`4.2117` R1）· `WER 1.66%` |
| **40 句未见表现力测试（`expr40`）** | 确定性 **`UTMOSv2`** / `whisper-small.en` WER | `3.5917` / `0.83%` | **3.6390** / **0.62%** *（3/484）* | **`+0.0473`** `UTMOSv2` · 未见表现力句子 WER 下降 `-25%` |
| **官方 `Seed-TTS-Eval EN`（1,088 句）** | `whisper-large-v3` WER（Official Mean / Corpus / Norm） | `2.657%` / `2.575%` *（M2）* | **2.413% / 2.397% / 2.091%** *（M `2.23% / 1.85%`）* | **81.43%** 完全匹配（`250/11,943` norm）；全量 1,088 句 **`UTMOSv2 3.6357`** · `UTMOST 4.0704 / eMOS 4.3282` |
| **6 个英文克隆录音棚预设（`PRE6`）** | `UTMOSv2` / `UTMOST`（`DEV6` 36 · 未见 `VAL12` 72） | `3.4224 / 3.8429` *（DEV6）* | **3.5477 / 3.8733** *（DEV6）* · **3.5315 / 3.8675** *（VAL12）* | `ML/MF/MH/FI/FA/FC` 物理预设优化（18 句 v2 `+0.0686`；`FC 3.498 / 3.973`，`1.07%` WER） |
| **5 种情绪 `EMOF0001-Gold`** | `EMO5`（40 句）`UTMOST` / `UTMOSv2` | `3.4132 / 3.3557` | **3.4070 / 3.3593** *（Neutral `3.979 / 3.603`）* | 137.6 KB FP16 FiLM，`0–150%` 强度，Neutral 比特级一致 |
| **中文（`CHCL0003` CJK LoRA）** | 盲测对比 Plan A（`Nat / Fid / Pron`）· CER · SHEET | Plan A `3.95 / 4.33 / 6.26` | **8–0–0 全胜**（`4.45 / 5.15 / 6.45`）· **1.30% CER** · **4.0607** | Nat +0.50 / Fid +0.82；英文比特级一致 |
| **日文（`CHCL0003` CJK LoRA）** | 盲测对比 Plan A（`Nat / Fid / Pron`）· SHEET | Plan A `4.64 / 4.77 / 6.92` | **8–0–0 全胜**（`5.79 / 6.25 / 7.30`）· **4.1090** | Nat +1.15 / Fid +1.48；内置 4 个精调日文预设 |
| **CSD 50 首唱歌（纯 FDTD）** | 综合距离（↓） | `0.557` | **0.557** *（0 漏音）* | 真人歌手基准：`0.00`（完全旁路腔体） |

> **关键工程保证**：
> - **默认 100% 浏览器离线（WebGPU + WASM SIMD128）**：说话合成在独立的 48 kHz Web Worker（`src/worker/`）内运行，由 WebGPU 计算着色器（`src/webgpu/`）加速并自动回退至 SIMD128 WASM —— 确保 AudioWorklet 在 `16–96 kHz` 设备采样率下始终零分配、不爆音。
> - **`CHCL0003` 下英文比特级一致**：`cavity_lang == 0` 绝不进入任何 CJK LoRA 分支；无论是否加载 `cavity-cjk-lora.chcl.gz`，Neutral、Happy、Angry、Sad、Surprise 的 SHA-256 输出 100% 相同。
> - **零涂抹 48 kHz 录音棚空气感**：所有说话声学腔体路径均采用无损 49-tap Kaiser 48↔24 kHz 拆分/合并滤波，原汁原味保留经过标定的 12–24 kHz FDTD 齿音与气声高频空气感。

### 2. 声音克隆（87 维物理声道 + 可选原生 24 kHz `CHCV8`）

声音可完全编码为 **87 维物理声道解剖参数（~700 B `.voice.json`）**，涵盖 Schroeder–Fant 切比雪夫面积函数、声道壁阻抗、侧腔与声门动力学；另可选单级原生 24 kHz `CHCV8` 说话人适配运行时（`tools/voice-clone/chcv8_clone_runtime.py`），对内置声线保持零回归。

| 评测集（严格未见句） | Top-1 说话人 ID | `WavLM-SV` | `ECAPA2` | 性别准确率 | UTMOS | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **6 位录音棚说话人（TSP 48 kHz，Chassis v8 `bal`）** | **97.2%** *（默认 `30.6%`）* | **0.8103** | **0.3230** | **100%** | **3.571** | ~700 B 便携 `.voice.json` |
| **12 位未见干净说话人（`wild_fast` v9）** | **50.0% / 41.7%** *（默认 `16.7%`）* | **0.7670** | **0.2845** | **100%** | **3.530** | 100% 合成数据训练编码器（0 条真实人声训练） |
| **5 种真实畸变环境（麦克风 EQ / 混响 / 噪声）** | **40.0%** *（默认 `20.0%`）* | **0.7238** | **0.1895** | **100%** | — | 已在 WASM 验证 EN → ZH 跨语种克隆 |

### 3. 引擎契约与实时资源占用

| 属性 | 实测值 | 保障机制 |
| :--- | :--- | :--- |
| **WASM 引擎二进制** | **SIMD128 Release**（`chimera.wasm`，`RUSTFLAGS="-C target-feature=+simd128"`） | `bun run wasm` |
| **离线纯 Rust 资产** | `prosody-en.chcf.gz`（**44.57 MB**，INT8 `q8`：`CHCF0002` + `ProsodyBrainV6` + `flags & 64` `SemGate` + `CHCV0008` `soup_v3_v4s500` + `EMOF0001-Gold` + `CHCV0004`）+ `sem-en.chsm.gz`（**8.14 MB**，`CHSM0001`）+ `g2p-en.chgp.gz`（**1.03 MB**）+ `cmudict.txt.gz`（**0.87 MB**）= **英文总计 54.6 MB**（`< 60 MB`）· `cavity-cjk-lora.chcl.gz`（**7.15 MiB**） | 纯 Rust / WebGPU 运行于 Web Worker；0 分配 AudioWorklet |
| **实时 FDTD CPU 负载** *（单核，128 采样块）* | **~34–36%**（`os=2`，96 kHz FDTD）/ **~16.8%**（`os=1`） | `cargo run --release --example bench` |
| **音频线程堆内存分配** | **0 bytes** | `cargo test --test core_alloc` & `realtime` |
| **采样率稳定性** | **16 kHz – 96 kHz**（零 NaN，兼容蓝牙耳机） | `cargo test --test engine the_voice_holds` |
| **确定性与块大小无关性** | 跨块大小与原生/WASM **比特级一致** | 完整 Cargo workspace + 159 个 Bun 测试（267,376 条断言） |

</details>

---

<a id="architecture"></a>
## 系统架构

```mermaid
flowchart LR
    subgraph Frontends["控制与构音前端（音频线程外）"]
        Text["文本 / IPA / 歌词\nEN · ZH · JA · TR · FI · KO · RU"]
        Prosody["纯 Rust CHCF0002 + ProsodyBrainV6 (sem_dim=72) + CHSM0001 (8.14 MB)\n+ flags&64 SemGate + CHCV0008 + EMOF0001-Gold + CHGP0001 G2P (1.00 MB)"]
        Clone["声音克隆\n5–15 s 音频 → 87 维 .voice.json (~700 B)\n浏览器端 WebGPU + 可选 24 kHz CHCV8"]
        Live["3D CT 剖面 / MIDI / Beatbox"]
    end

    subgraph Engine["Universal Throat 核心 · Rust / WASM SIMD128 / WebGPU"]
        Plan["手势乐谱与构音动力学"]
        Anat["2D/3D 解剖几何 → 声道截面积函数"]
        Src["声源\nPlan-A Velvet / Birkholz–Titze 动态拉链声门\n非对称四质量喉部 · 闭环鸣管 · 气流阀"]
        FDTD["分支交错网格 FDTD 气道\n96–192 kHz · Borda–Carnot · Kolmogorov 射流\n软组织壁 · 650 Hz 黏膜 · 侧腔"]
        Prop["Flanagan 唇辐射 + 3D 头部障板 + 气管/躯干\n说话模式：CHCV0008 (S1-V9 + RFM + Vocos-24k) + EMOF0001 + CHCL0003"]
    end

    subgraph Surfaces["交互界面与遥测 (~60 Hz)"]
        Web["浏览器 Speak Studio (中文 / EN / 日本語)\n48 kHz Web Worker + WebGPU · 3D CT 透明喉咙"]
        DAW["CLAP · VST3 · AU 插件"]
        CLI["原生 CLI、批处理守护进程与 FastAPI 服务"]
    end

    Text --> Prosody --> Plan
    Clone --> Anat
    Clone --> Src
    Live --> Plan
    Plan --> Anat --> FDTD
    Src --> FDTD --> Prop
    Prop --> Web
    Prop --> DAW
    Prop --> CLI
```

<details>
<summary><strong>深入原理：13 层 CGS 物理声道管线与仓库结构</strong></summary>

<br />

### 13 层物理声道管线与说话声学腔体

直接基于 CGS 流体力学（$\rho = 1.14\times 10^{-3}\,\text{g/cm}^3$, $c = 35\,000\,\text{cm/s}$, $\mu = 1.86\times 10^{-4}\,\text{P}$）实时求解，**零音频采样回放**；唱歌、Beatbox、跨物种与实时器官演奏全程 100% 纯 FDTD 运行：

1. **Plan-A Velvet 与动态拉链声门**：清浊音门控的基频同步 Birkholz–Titze 纵向拉链闭合（`dp_couple = 0.80`、`onset_couple = 0.75`、`oq_dyn = 1.42`、`zipper_wedge = 0.265 M / 0.26 F`、`fold_open_phase_bias = 0.035`）、48 ms AR(1) 生理相关周期微扰、1.58× LF 式加速黏膜闭合、凹形张开（`open_skew = 1.50 M / 1.34 F`）、Holmberg 对话模态开商（`-0.10 M / -0.12 F`）、180 Hz 以上环甲肌声带变薄与柔和尾音去浊化。
2. **基频同步声门射流吸气噪声**：由同一求解步的实时声门流量调制的雷诺数平方（$Re^2 - Re_c^2$）气动偶极子吸气噪声。
3. **分支交错网格 FDTD 气道**：每条分支内置隐式二次 Borda–Carnot 非线性动能损耗、比特级 FDTD 缓存，在任意缩窄面积比与 **16–96 kHz** 设备采样率下无条件稳定。
4. **Ishizaka–Flanagan 软组织 + 硬腭壁**：按解剖分区的柔性质量–弹簧–阻尼管壁（咽部 `3.20 / 2200`，口腔 `2.10 / 1300`）、无源 RLC B2/B3 壁导纳以及 **无源 RC 黏热边界层壁损耗**（`>2.8 kHz`，零直流泄漏）。
5. **650 Hz 非辐射咽部黏膜谐振器**：二阶组织吸收器（$Q = 0.9$, $R = 18\,000\,\text{dyn}\cdot\text{s/cm}^3$），突破惯性壁导纳上限 $1/(2\omega m)$，消除 500–1000 Hz 合成腔体闷响。
6. **四阶 Kolmogorov 湍流耗散 + 门齿障碍声源**：平滑气动级联 + 11.4 kHz 女性齿槽 `/s/` 与 10.8 kHz 下门齿擦音上限，还原逼真的 `/s z ʃ ʒ/` 与塞音爆破。
7. **解剖侧腔与 Phase 4–5B 构音**：开放式 3.8 kHz 鼻腔、双侧**梨状窝**（0.80× 女性解剖缩放）、**会厌谷**（5.0–5.5 kHz 反共振）、**蝶窦**（~1.0 kHz 鼻腔共振）、更短的女性声带管道、卷舌后去卷 `/ɫ/` 与扎实的 `/ɝ/` F3、语境前软腭封闭及 VISC。
8. **3D 有限头部障板与远场辐射**：物理 Flanagan 辐射（$\mathrm{d}U_L/\mathrm{d}t = p_{\text{lip}}/L_r$）结合 Levine–Schwinger 3D 有限头部障板（`lipBaffle = 0.50 M / 0.95 F`）、气管/胸壁辐射、13.5 kHz 空气吸收及 12 镜像源躯干/录音棚早期反射。
9. **说话模式 `CHCV0008` 声学腔体、`EMOF0001-Gold` 与 `CHCL0003` CJK LoRA**：48 kHz 说话模式下，原始 FDTD 经过无损 49-tap Kaiser 48↔24 kHz 拆分/合并（完整保留标定的 12–24 kHz 录音棚空气感），进入整句非因果 `S1-V9` + 零涂抹 Rectified Flow Matching（`RFM`）+ 后置 Mel 去雾与去锯齿平滑 + `Vocos-24k` 管线，并在非 48 kHz 采样率下回退至内嵌 `CHCV0004`。全管线卸载至专用 48 kHz Speak Web Worker 环形流中的 **WebGPU 计算着色器**（`shader-f16`、分块 `stem2d`、BindGroup 缓存）并支持 **WASM SIMD128** 回退，确保 AudioWorklet 零分配。轻量级 `EMOF0001-Gold` FiLM 提供 5 种情绪控制（`0–150%` 强度，Neutral 比特级一致），可选 `CHCL0003`（`public/data/cavity-cjk-lora.chcl.gz`，7.15 MiB gz）在不改变英文哪怕一个比特的前提下适配中文与日文。调用 `set_spoken_english(false)` 可完全旁路声学腔体（唱歌、Beatbox 与动物始终为 100% 纯 FDTD）。

### 仓库目录结构

- `crates/chimera/` — 零分配 Rust FDTD 物理声道核心引擎、声源、解剖模型、语音学、纯 Rust `CHCF0002`/`ProsodyBrainV6`/`CHSM0001`/`CHGP0001`、`CHCV0008` `soup_v3_v4s500` RFM/Vocos-24k、`EMOF0001-Gold` 及 `CHCL0003` CJK LoRA
- `crates/chimera-wasm/` — 供 Speak Web Worker 与 AudioWorklet 调用的 WebAssembly SIMD128 C-ABI 桥接层
- `crates/chimera-cli/` — 原生离线渲染器、批处理渲染守护进程、声道诊断与元音/辅音标定工具
- `crates/chimera-plugin/` — 跨平台 CLAP、VST3 与 AU DAW 乐器插件
- `src/` — 三语（`中文 / EN / 日本語`）React 工作室 UI、48 kHz Speak Web Worker（`src/worker/`）、WebGPU `CHCV0008`/`EMOF0001`/`CHCL0003` 计算着色器（`src/webgpu/`）、AudioWorklet 处理器、BodyParts3D CT 透明解剖模型、全身神经 X 光绑定骨骼与歌唱引擎
- `public/` — 运行时词典、随仓打包的纯 Rust `.chcf.gz` / `.chcl.gz` / `.chgp.gz` / `.bin.gz` 模型、字体与 BodyParts3D CT 网格
- `tools/api-server/` — FastAPI HTTP REST 服务器（兼容 OpenAI 的 `/v1/audio/speech`、`/v1/voices/clone`、`/v1/audio/sing`、`/v1/audio/beatbox`、`/v1/audio/creature`、Swagger `/docs`）
- `tools/voice-clone/` — 纯物理 87 维声音克隆管线、原生 24 kHz `CHCV8` 运行时、零样本合成编码器与本地 HTTP 服务
- `tools/prosody-server/` — 可选的本地 GPU 神经韵律服务（`EN`、`ZH`、`JA`）
- `tests/` — Bun、WASM、WebGPU 解析器、Speak Worker 环形缓冲、ABI、骨骼绑定、韵律与 UI 测试套件

</details>

---

## 开源协议（License）

源代码采用 **[MIT License](LICENSE)** 协议开源，仓库内不存储或分发任何受版权保护的音频。  
第三方资源许可：[CMUdict](public/data/CMUDICT-LICENSE.txt) · [Mandarin Pinyin](public/data/MANDARIN-PINYIN-LICENSE.txt) · [OpenJTalk Dic](public/data/OPENJTALK-DIC-LICENSE.txt) · [UD NLP](public/data/NLP-UD-LICENSE.txt) · [BodyParts3D CT](public/models/ATTRIBUTION.md) · `public/fonts/` · CC0 人体绑定网格。
