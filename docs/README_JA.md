<div align="center">

[English](../README.md) · [简体中文](README_ZH.md) · **日本語**

<br />

<img src="banner.jpg" alt="Universal Throat — 他のモデルがトークンを予測する場所で、これは舌を持つ。" width="100%" />

# Universal Throat

### *他のモデルがトークンを予測する場所で、これは舌を持つ。*

ブラウザの中でリアルタイムに呼吸する **3D 物理声道エンジン**（**Rust / WASM SIMD128 / WebGPU**）。  
**インストール不要・Python 不要・録音サンプルゼロ**：ブラウザを開くだけで **5 秒のオフライン音声クローン**、キャラクタークリエイターのように声道解剖を自在に造形し、英語・中国語・日本語・IPA の発話、5 種類の感情表現、純物理歌唱、ビートボックス、そして鳴禽・猫・狼・象など **8 種類の生き物** へと変身します。

<br />

[![3D Studio を今すぐ試す](https://img.shields.io/badge/3D_Studio_を試す-インストール不要-10b981?style=for-the-badge&logo=googlechrome&logoColor=white)](https://noizai.github.io/universal-throat/)
&nbsp;
[![クリスマス映像](https://img.shields.io/badge/クリスマス映像-Silent_Night-dc2626?style=for-the-badge&logo=youtube&logoColor=white)](#christmas-film)
&nbsp;
[![クイックスタート](https://img.shields.io/badge/クイックスタート-CLI_%26_Web-1f2937?style=for-the-badge&logo=rust&logoColor=white)](#quick-start)
&nbsp;
[![REST API](https://img.shields.io/badge/REST_API-OpenAI_互換-3b82f6?style=for-the-badge&logo=fastapi&logoColor=white)](#rest-api)

<br />

[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](../LICENSE)
[![Official UTMOSv2](https://img.shields.io/badge/UTMOSv2-3.693%20(Seed%203.636)-10b981.svg)](#benchmarks)
[![Seed-TTS-Eval EN](https://img.shields.io/badge/Seed--TTS--Eval%20EN%20WER-2.41%25%20(2.09%25%20norm)-10b981.svg)](#benchmarks)
[![Audio Thread](https://img.shields.io/badge/Audio%20Thread-0%20Alloc%20%7C%2016--96%20kHz-3b82f6.svg)](#benchmarks)

</div>

---

> **謝辞：** 物理声道シンセシスの着想とオープンソースの礎を築いてくれた **[CHIMERA](https://github.com/jamesondh/chimera-vocal-synth)**（Jameson Hodge 氏）に心より感謝いたします。

<a id="christmas-film"></a>
## 🎄 映像作品：*Silent Night*（クリスマス特別版）

https://github.com/user-attachments/assets/0dcaf5da-1e54-4163-acec-140ee6b653b7

<sub>*録音ボーカル一切なし —— 100% Universal Throat による物理合成。* · <a href="https://x.com/WeijiaChen79758/status/2134982317227852194">X で視聴・シェア →</a> · <a href="https://noizai.github.io/universal-throat/">3D Studio を開く →</a></sub>

---

## なぜ「発声器官そのもの」をシミュレートするのか？

現代の TTS は声を波形や離散トークンの統計分布として扱い、巨大なサーバーを必要とし、未知の音素や極端なピッチ遷移、人間以外の声道に直面すると破綻します。**Universal Throat** は **器官そのもの** —— 肺、動的声門または鳥類の双声鳴管（シリンックス）、軟組織の咽頭・口腔壁、側腔、舌、顎、唇 —— を、ヒープ確保ゼロの **96–192 kHz 分岐スタガードグリッド FDTD 気道** でリアルタイムに決定論的に解きます。

| モダリティ | できること |
| :--- | :--- |
| **発話（Speech）** | EN / ZH / JA・任意 IPA · 5 種類の感情（`0–150%`）· 48 kHz WebGPU / WASM オフライン実行 |
| **音声クローン（Voice Cloning）** | 5〜15 秒の音声 → **87 パラメータの `.voice.json`（約 700 バイト）** 物理声道レシピ —— **ブラウザ内 WebGPU 100% 完結**（INT8 ECAPA2、Python サーバー不要）、オプションでローカル 24 kHz `CHCV8` 適応 |
| **歌唱（Singing）** | 歌詞 + MIDI（EN / JA / KO / RU）· 100% 純 FDTD（音響キャビティ完全バイパス） |
| **ビートボックス（Beatbox）** | キック、スネア、ハイハット、リップベース、インワードスネアを閉鎖と唇リードの物理のみで生成 |
| **3D Studio & DAW** | ダーク `中文 / EN / 日本語` 3D CT スタジオ、声齢（Vocal Age）スライダー、Web MIDI、CLAP / VST3 / AU プラグイン |
| **異種生物（Cross-Species）** | 連続 `BodyMix` 変形 + 純 FDTD による 8 種：鳴禽、猫、アリゲーター、象、狼、ウシガエル、ヘラジカ、ウェッデルアザラシ |

---

<a id="v2"></a>
## v1 → v2

5 年前の **v1** は、ブラックボックスと旧 PyTorch 1.9 環境、そして膨大な重みを通して、外側から声の輪郭をなぞる仕組みでした。  
現在の **v2** はその骨格をすべて作り直し、本物の喉を手に入れました —— 肺、声帯、舌、さらには鳴禽の双声鳴管までもが、ブラウザの中でリアルタイムに息をします。

| 比較項目 | v1 (2021) | **v2 (2026)** |
| :--- | :--- | :--- |
| **アーキテクチャ** | PyTorch SV2TTS（GE2E + Tacotron2 + WaveRNN / HiFi-GAN） | 第一原理 96–192 kHz FDTD 物理声道 + WebGPU 音響キャビティ |
| **音声クローン** | ブラックボックスな 256 次元話者埋め込み | **87 次元の編集可能な声道解剖 `.voice.json`（約 700 バイト）** · **ブラウザ内 WebGPU 実行** |
| **導入・実行環境** | 旧 Python / PyTorch 1.9 / CUDA 環境構築が必要 | **ブラウザでインストール不要**（100% オフライン WebGPU / WASM）· Rust CLI · FastAPI · CLAP / VST3 / AU |
| **モダリティ・言語** | 中国語 TTS / 音声クローンのみ | EN / ZH / JA・IPA 発話 · 5 感情 · 歌唱 · ビートボックス · 3D CT 解剖 · **8 種の純物理生物** |
| **音質・フットプリント** | 16–22 kHz 旧ボコーダ、巨大なチェックポイント | **48 kHz スタジオ空気感** · **オーディオ処理スレッド 0 確保** · **英語オフライン総容量 54.6 MB** |

> **2021 年の旧 PyTorch v1 コードが必要な場合**：`v1-legacy` ブランチにそのまま保存されています（`git checkout v1-legacy`）。

---

<a id="quick-start"></a>
## クイックスタート

**ブラウザ（インストール不要）：** インタラクティブな 3D スタジオを今すぐ開く → **[noizai.github.io/universal-throat](https://noizai.github.io/universal-throat/)**

**ローカルで 3D Studio を起動**（Rust `wasm32-unknown-unknown` と [Bun](https://bun.sh) が必要）：

```bash
cd web && bun install && bun run dev   # http://127.0.0.1:5317
bun run test                           # Rust 68 スイート + WASM/UI 142 テスト
```

**ネイティブ Rust CLI：**

```bash
cargo run --release -p chimera-cli -- render text "Every sound comes from air and geometry." --conformer --out speech.wav
cargo run --release -p chimera-cli -- render text "No samples. Just physics." --conformer --profile speaker.voice.json --out cloned.wav
cargo run --release -p chimera-cli -- render text "Pure physics." --out speech_raw.wav
```

<a id="rest-api"></a>
**OpenAI 互換 REST API**（Swagger UI は `/docs`）：

```bash
cargo build --release -p chimera-cli
python3 tools/api-server/server.py --host 0.0.0.0 --port 8780
```

```bash
# 日本語 TTS（ネイティブ日本語キャビティ & プリセット）
curl -X POST http://127.0.0.1:8780/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"すべての音は、空気と幾何学から生まれます。","voice":"ja_haruka","emotion":"happy","emotion_intensity":1.0}' \
  --output speech_ja.wav

# 英語 TTS
curl -X POST http://127.0.0.1:8780/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Every sound comes from air and geometry.","voice":"fa","emotion":"happy","emotion_intensity":1.0}' \
  --output speech.wav
```

<details>
<summary><strong>全 API エンドポイント・音声クローン・オプションのローカル GPU サービス</strong></summary>

<br />

FastAPI サーバー（`tools/api-server/server.py`）は永続的な `chimera render daemon` を自動起動し、`web/public/data/prosody-en.chcf.gz`（`CHCV0008` + `EMOF0001-Gold`）および `web/public/data/cavity-cjk-lora.chcl.gz`（`CHCL0003` CJK LoRA）を自動検出します。

| エンドポイント | 説明 |
| :--- | :--- |
| `GET /health` | エンジン、Conformer（`CHCF0010` / `CHCV0008`）、音声クローンバックエンドの状態確認 |
| `GET /v1/voices` | ベース声道（`male`/`female`/`child`）、5 種の造形プリセット、6 種の英語スタジオクローン（`ml`/`mf`/`mh`/`fi`/`fa`/`fc`）、5 種の中国語プリセット（`zh_*`）、4 種の日本語プリセット（`ja_*`）、カスタムクローン一覧 |
| `POST /v1/audio/speech` | OpenAI 互換 TTS（`EN`/`ZH`/`JA`/`IPA`、5 感情 + `emotion_intensity`、カスタム `.voice.json`、`wav`/`mp3`/`ogg`/`flac`） |
| `POST /v1/voices/clone` | 2〜15 秒の音声から 87 次元 `.voice.json` 声道プロファイルを逆算（オプションでネイティブ 24 kHz `CHCV8` 適応）し、再利用可能な `voice_id` を登録 |
| `POST /v1/audio/sing` | 歌詞 + MIDI `[note, beats]` ペアからの物理歌唱合成 |
| `POST /v1/audio/beatbox` | プリセットまたは独自パターンによる調音ビートボックス合成 |
| `POST /v1/audio/creature` | 異種生物合成（`songbird`、`seal`、`alligator`、`elephant`、`wolf`、`cat`、`elk`、`frog`） |

```bash
# 純物理音声クローン（2〜15 秒の参照音声 -> 700 バイト解剖プロファイル + voice_id）
curl -X POST http://127.0.0.1:8780/v1/voices/clone \
  -F "file=@reference.wav" -F "mode=fast" -F "name=my_voice"

# 声道フォルマント・帯域幅・鼻腔漏れ・ピッチ診断
cargo run --release -p chimera-cli -- diagnose

# リアルタイム CPU 負荷ベンチマーク
cargo run --release -p chimera --example bench
```

- **音声クローン（ブラウザ WebGPU + オプションのローカルサーバー）**：Speak Studio の `+ Clone` は **ブラウザ内の WebGPU で 100% 動作**（`voice-clone.chvc.gz`、INT8 ECAPA2 —— Python サーバー不要）します。`tools/voice-clone/server.py`（`127.0.0.1:8767`）はオプションのネイティブ 24 kHz `CHCV8` 話者適応およびサーバー側 `/v1/voices/clone` API 用として引き続き利用可能です。
- **オプションのローカル GPU 韻律サーバー（`tools/prosody-server/`）**：中国語（`zh_server.py` :8768）、日本語（`ja_server.py` :8769）、英語 G384（`server.py` :8766）の韻律サーバーを任意で起動可能。デフォルトでは英語・中国語・日本語の読み上げはすべてブラウザ内で 100% オフライン実行されます。

</details>

---

<a id="benchmarks"></a>
## ベンチマーク

すべて 48 kHz の本番 Rust パイプライン（`CHCF0002` + `ProsodyBrainV6` + `CHSM0001` + `flags & 64` `SemGate` + `CHCV0008` `soup_v3_v4s500` + `EMOF0001-Gold` + ネイティブ ZH/JA キャビティ）でエンドツーエンド計測。**学習時の MOS/UTMOS/UTMOSv2 損失は厳密に 0.00**、評価リークゼロです。

| 指標 | 結果 | 備考 |
| :--- | :---: | :--- |
| **英語 80 文 決定論的 `UTMOSv2` / WER** | **3.693** *（女性 3.703 / 男性 3.683）* / **1.66%** | スプリント前比 `+0.060`（実スタジオ `ORACLE_24 = 3.827`）；`expr40 3.639 / 0.62% WER` |
| **公式 `Seed-TTS-Eval EN`（1,088 発話）** | **2.413% WER** *（2.091% norm）* · **3.636 `UTMOSv2`** | `openai/whisper-large-v3`（男性 `2.23% / 1.85%`）、**81.4%** 完全一致 · `UTMOST 4.070 / eMOS 4.328` |
| **英語クローン 6 プリセット（`PRE6`、未知文 `VAL12`）** | **3.532 `UTMOSv2`** · **3.868 `UTMOST`** · **1.07% WER** | 18 文 `UTMOSv2` `+0.069`（`DEV6 3.548 / 3.873`；`FC 3.498 / 3.973`） |
| **ZH / JA `CHCL0003` ブラインド A/B（対 Plan A）** | **16–0–0 全勝** · **1.30% 中国語 CER** | LoRA 有無で英語出力の SHA-256 ビット完全一致 |
| **音声クローン（スタジオ 6 話者・未知文）** | **97.2% Top-1 ID** · `~700 B` | デフォルト `30.6%` 対比 · `0.8103` WavLM-SV · 性別精度 `100%` |
| **CSD 50 曲歌唱（純 FDTD）** | **0.557** *（音抜け 0）* | 実歌手基準：`0.00`（キャビティバイパス） |
| **リアルタイム性能・容量** | **0 B 確保** · **英語総計 54.6 MB**（`< 60 MB`） | `16–96 kHz` 安定 · `prosody-en.chcf.gz` **44.57 MB**（`q8`）+ `sem-en.chsm.gz` **8.14 MB** |

<details>
<summary><strong>詳細なベンチマーク表とエンジニアリング保証</strong></summary>

<br />

### 1. 英語発話品質・Seed-TTS-Eval EN・クローンプリセット・CJK

| スイート | 指標 | 従来（`CHCV0002` / スプリント前） | **現行（`CHSM0001` + `ProsodyBrainV6` + `CHCV0008` `soup_v3_v4s500`）** | 備考 |
| :--- | :--- | :---: | :---: | :--- |
| **80 文英語（`sentences.tsv`）** | 決定論的 **`UTMOSv2`**（ALL80 / F40 / M40 / Held） | `3.6329` *（前）* | **3.6928 / 3.7029 / 3.6827 / 3.6472** | **`+0.0599`**（実スタジオ `ORACLE_24 = 3.8274`）；`UTMOST 4.1868`（`4.2117` R1）· `WER 1.66%` |
| **40 文 未知表現発話（`expr40`）** | 決定論的 **`UTMOSv2`** / `whisper-small.en` WER | `3.5917` / `0.83%` | **3.6390** / **0.62%** *（3/484）* | **`+0.0473`** `UTMOSv2` · 未知表現文の WER `-25%` |
| **公式 `Seed-TTS-Eval EN`（1,088 発話）** | `whisper-large-v3` WER（Official Mean / Corpus / Norm） | `2.657%` / `2.575%` *（M2）* | **2.413% / 2.397% / 2.091%** *（M `2.23% / 1.85%`）* | **81.43%** 完全一致（`250/11,943` norm）；全 1,088 文 **`UTMOSv2 3.6357`** · `UTMOST 4.0704 / eMOS 4.3282` |
| **英語クローン 6 プリセット（`PRE6`）** | `UTMOSv2` / `UTMOST`（`DEV6` 36 · 未知 `VAL12` 72） | `3.4224 / 3.8429` *（DEV6）* | **3.5477 / 3.8733** *（DEV6）* · **3.5315 / 3.8675** *（VAL12）* | `ML/MF/MH/FI/FA/FC` 物理プリセット最適化（18 文 v2 `+0.0686`；`FC 3.498 / 3.973`、`1.07%` WER） |
| **5 感情 `EMOF0001-Gold`** | `EMO5`（40 文）`UTMOST` / `UTMOSv2` | `3.4132 / 3.3557` | **3.4070 / 3.3593** *（Neutral `3.979 / 3.603`）* | 137.6 KB FP16 FiLM、`0–150%` 強度、Neutral ビット完全一致 |
| **中国語（`CHCL0003` CJK LoRA）** | ブラインド A/B 対 Plan A（`Nat / Fid / Pron`）· CER · SHEET | Plan A `3.95 / 4.33 / 6.26` | **8–0–0 全勝**（`4.45 / 5.15 / 6.45`）· **1.30% CER** · **4.0607** | Nat +0.50 / Fid +0.82；英語ビット完全一致 |
| **日本語（`CHCL0003` CJK LoRA）** | ブラインド A/B 対 Plan A（`Nat / Fid / Pron`）· SHEET | Plan A `4.64 / 4.77 / 6.92` | **8–0–0 全勝**（`5.79 / 6.25 / 7.30`）· **4.1090** | Nat +1.15 / Fid +1.48；厳選日本語プリセット 4 種収録 |
| **CSD 50 曲歌唱（純 FDTD）** | 総合距離（↓） | `0.557` | **0.557** *（音抜け 0）* | 実歌手基準：`0.00`（キャビティバイパス） |

> **主要なエンジニアリング保証**：
> - **デフォルト 100% ブラウザオフライン（WebGPU + WASM SIMD128）**：発話合成は専用の 48 kHz Web Worker 内で WebGPU コンピュートシェーダー（自動 SIMD128 WASM フォールバック付）により実行され、AudioWorklet は 16–96 kHz 全レートで厳密にゼロアロケーション・グリッチフリーを維持します。
> - **`CHCL0003` 下での英語ビット完全一致**：`cavity_lang == 0` は CJK LoRA 分岐に一切入らず、`cavity-cjk-lora.chcl.gz` の有無によらず全 5 感情の SHA-256 出力が 100% 一致します。
> - **48 kHz スタジオ空気感の無劣化保持**：無損失 49-tap Kaiser 48↔24 kHz 分割/統合フィルタにより、較正済み 12–24 kHz FDTD 歯擦音・息成分をそのまま透過させます。

### 2. 音声クローン（87 次元物理声道 + オプション 24 kHz `CHCV8`）

| 評価スイート（厳密に未知文） | Top-1 話者 ID | `WavLM-SV` | `ECAPA2` | 性別精度 | UTMOS | 備考 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **スタジオ 6 話者（TSP 48 kHz、Chassis v8 `bal`）** | **97.2%** *（デフォルト `30.6%`）* | **0.8103** | **0.3230** | **100%** | **3.571** | 約 700 バイトの `.voice.json` |
| **未知クリーン 12 話者（`wild_fast` v9）** | **50.0% / 41.7%** *（デフォルト `16.7%`）* | **0.7670** | **0.2845** | **100%** | **3.530** | 100% 合成データ学習エンコーダ（実人声学習 0 件） |
| **実環境劣化 5 条件（マイク EQ / 残響 / ノイズ）** | **40.0%** *（デフォルト `20.0%`）* | **0.7238** | **0.1895** | **100%** | — | WASM での EN → ZH クロスリンガル検証済 |

### 3. エンジン契約とリアルタイム負荷

| 項目 | 実測値 | 検証手段 |
| :--- | :--- | :--- |
| **WASM エンジンバイナリ** | **SIMD128 Release**（`chimera.wasm`、`RUSTFLAGS="-C target-feature=+simd128"`） | `bun run wasm` |
| **オフライン純 Rust アセット** | `prosody-en.chcf.gz`（**44.57 MB**、INT8 `q8`）+ `sem-en.chsm.gz`（**8.14 MB**）+ `g2p-en.chgp.gz`（**1.03 MB**）+ `cmudict.txt.gz`（**0.87 MB**）= **英語合計 54.6 MB**（`< 60 MB`）· `cavity-cjk-lora.chcl.gz`（**7.15 MiB**） | Web Worker 内 Pure Rust / WebGPU；0-alloc AudioWorklet |
| **リアルタイム FDTD CPU 負荷** *（1 コア、128 サンプル）* | **~34–36%**（`os=2`、96 kHz FDTD）/ **~16.8%**（`os=1`） | `cargo run --release --example bench` |
| **オーディオスレッドのヒープ確保** | **0 bytes** | `cargo test --test core_alloc` & `realtime` |
| **サンプルレート安定性** | **16 kHz – 96 kHz**（NaN ゼロ、Bluetooth ヘッドセット対応） | `cargo test --test engine the_voice_holds` |
| **決定論性・ブロック不変性** | ブロックサイズおよび Native / WASM 間で **ビット完全一致** | 全 Cargo workspace + Bun 159 テスト（267,376 アサーション） |

</details>

---

<a id="architecture"></a>
## アーキテクチャ

```mermaid
flowchart LR
    subgraph Frontends["制御・調音フロントエンド（オーディオスレッド外）"]
        Text["テキスト / IPA / 歌詞\nEN · ZH · JA · KO · RU"]
        Prosody["Pure-Rust CHCF0002 + ProsodyBrainV6 (sem_dim=72) + CHSM0001 (8.14 MB)\n+ flags&64 SemGate + CHCV0008 + EMOF0001-Gold + CHGP0001 G2P (1.00 MB)"]
        Clone["音声クローン\n5–15 s 音声 → 87 次元 .voice.json (~700 bytes)\nブラウザ WebGPU + オプション 24 kHz CHCV8"]
        Live["3D CT 断面 / MIDI / ビートボックス"]
    end

    subgraph Engine["Universal Throat コア · Rust / WASM SIMD128 / WebGPU"]
        Plan["調音ジェスチャースコア & ダイナミクス"]
        Anat["2D/3D 解剖形状 → 声道断面積関数"]
        Src["音源\nPlan-A Velvet / Birkholz–Titze 動的ジッパー声門\n非対称 4 質量喉頭 · 閉ループ鳴管 · 気流弁"]
        FDTD["分岐スタガードグリッド FDTD 気道\n96–192 kHz · Borda–Carnot · Kolmogorov 噴流\n軟組織壁 · 650 Hz 粘膜 · 側腔"]
        Prop["Flanagan 口唇放射 + 3D 頭部バッフル + 気管/胴体\n発話モード：CHCV0008 (S1-V9 + RFM + Vocos-24k) + EMOF0001 + CHCL0003"]
    end

    subgraph Surfaces["サーフェス & テレメトリ (~60 Hz)"]
        Web["ブラウザ Speak Studio (中文 / EN / 日本語)\n48 kHz Web Worker + WebGPU · 3D CT 半透明声道"]
        DAW["CLAP · VST3 · AU プラグイン"]
        CLI["ネイティブ CLI・バッチデーモン・FastAPI サーバー"]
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
<summary><strong>ディープダイブ：13 層 CGS 物理スタックとリポジトリ構成</strong></summary>

<br />

### 13 層物理スタックと発話音響キャビティ

CGS 流体力学（$\rho = 1.14\times 10^{-3}\,\text{g/cm}^3$, $c = 35\,000\,\text{cm/s}$, $\mu = 1.86\times 10^{-4}\,\text{P}$）で直接リアルタイム求解。**サンプル再生は一切行わず**、歌唱・ビートボックス・生物・ライブ演奏は 100% 純 FDTD で動作します：

1. **Plan-A Velvet & 動的ジッパー声門**：有声ゲート付きピッチ同期 Birkholz–Titze 縦方向ジッパー閉鎖、48 ms AR(1) 生理的周期ゆらぎ、1.58× LF 加速粘膜閉鎖、凹状開放、180 Hz 以上の輪状甲状筋による声帯薄膜化。
2. **ピッチ同期声門噴流気息音**：同一ソルバーステップのリアルタイム声門流により変調されるレイノルズ数二乗（$Re^2 - Re_c^2$）空力双極子ノイズ。
3. **分岐スタガードグリッド FDTD 気道**：各分岐での陰的二次 Borda–Carnot 非線形運動エネルギー損失とビット厳密 FDTD キャッシュ。任意の狭窄比および **16–96 kHz** で無条件安定。
4. **Ishizaka–Flanagan 軟組織 + 硬口蓋壁**：咽頭・口腔で解剖学的に区画された質量–ばね–ダンパ壁、受動 RLC B2/B3 壁アドミタンス、**受動 RC 粘熱境界層壁損失**（`>2.8 kHz`、DC リークゼロ）。
5. **650 Hz 非放射咽頭粘膜共振器**：二次組織吸収体（$Q = 0.9$, $R = 18\,000\,\text{dyn}\cdot\text{s/cm}^3$）により 500–1000 Hz 帯の合成的なこもりを除去。
6. **4 次 Kolmogorov 乱流散逸 + 切歯障害音源**：滑らかな空力カスケードと歯擦音上限キャップによる自然な `/s z ʃ ʒ/` と破裂音。
7. **解剖学的側腔 & Phase 4–5B 調音**：開放 3.8 kHz 鼻腔、両側**梨状陥凹**、**喉頭蓋谷**（5.0–5.5 kHz 反共振）、**蝶形骨洞**（~1.0 kHz 鼻腔共鳴）と VISC。
8. **3D 有限頭部バッフル & 遠距離放射**：Flanagan 放射 + Levine–Schwinger 3D 有限頭部バッフル、気管/胸壁放射、13.5 kHz 空気吸収、12 虚像音源による胴体/ブース初期反射。
9. **発話モード `CHCV0008` 音響キャビティ、`EMOF0001-Gold` & `CHCL0003` CJK LoRA**：48 kHz 発話時、無損失 49-tap Kaiser 48↔24 kHz 分割/統合を経て `S1-V9` + Rectified Flow Matching（`RFM`）+ `Vocos-24k` を WebGPU コンピュートシェーダーで処理。`set_spoken_english(false)` でキャビティを完全バイパスします。

### リポジトリ構成

- `crates/chimera/` — ゼロアロケーション Rust FDTD 物理声道コア、音源、解剖モデル、音声学、純 Rust `CHCF0002`/`ProsodyBrainV6`/`CHSM0001`/`CHGP0001`、`CHCV0008`、`EMOF0001-Gold`、`CHCL0003`
- `crates/chimera-wasm/` — Speak Web Worker / AudioWorklet 向け WebAssembly SIMD128 C-ABI ブリッジ
- `crates/chimera-cli/` — ネイティブオフラインレンダラー、バッチレンダリングデーモン、診断・較正ツール
- `crates/chimera-plugin/` — クロスプラットフォーム CLAP / VST3 / AU DAW プラグイン
- `web/` — 3 言語（`中文 / EN / 日本語`）React 3D スタジオ（`web/src/`）、48 kHz Speak Web Worker、WebGPU シェーダー、AudioWorklet、同梱辞書・モデルアセット（`web/public/`）、Bun/WASM/UI テスト（`web/tests/`）
- `docs/` — 多言語ドキュメント（`docs/README_ZH.md`、`docs/README_JA.md`）とメディアアセット
- `tools/api-server/` — OpenAI 互換 FastAPI REST サーバー（Swagger `/docs`）
- `tools/voice-clone/` — 純物理 87 次元音声クローンパイプライン、ネイティブ 24 kHz `CHCV8` ランタイム、ローカル HTTP サーバー
- `tools/prosody-server/` — オプションのローカル GPU 神経韻律サーバー（`EN`、`ZH`、`JA`）

</details>

---

## ライセンス

ソースコードは **[MIT License](../LICENSE)** の下で公開されています。著作権保護された音声は一切保存・配布していません。  
サードパーティ資産ライセンス：[CMUdict](../web/public/data/CMUDICT-LICENSE.txt) · [Mandarin Pinyin](../web/public/data/MANDARIN-PINYIN-LICENSE.txt) · [OpenJTalk Dic](../web/public/data/OPENJTALK-DIC-LICENSE.txt) · [UD NLP](../web/public/data/NLP-UD-LICENSE.txt) · [BodyParts3D CT](../web/public/models/ATTRIBUTION.md) · `web/public/fonts/` · CC0 人体リグメッシュ。
