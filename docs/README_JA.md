<div align="center">

[English](../README.md) · [简体中文](README_ZH.md) · **日本語**
&nbsp;&nbsp;|&nbsp;&nbsp;
[3D ライブプレビュー](#live-preview) · [6 つのモダリティ](#modalities) · [異種生物](#species) · [ベンチマーク](#benchmarks) · [アーキテクチャ](#architecture) · [クイックスタート](#quick-start) · [REST API](#rest-api)

<br />

<a href="https://storage.googleapis.com/noiz_video_public/universal-throat/Universal-Throat-Atlas-Web.mp4">
  <img src="banner.jpg" alt="Universal Throat — 映像を再生（音声オン）" width="100%" />
</a>

<br />

<h3>ブラウザの中でリアルタイムに呼吸する 3D 物理声道エンジン（Rust · WASM SIMD128 · WebGPU）</h3>

**インストール不要・Python 不要・録音サンプルゼロ**：ブラウザを開くだけで **5 秒のオフライン音声クローン**、キャラクタークリエイターのように声道解剖を自在に造形し、英語・中国語・日本語・IPA の発話、5 種類の感情表現、純物理歌唱、ビートボックス、そして鳴禽・猫・狼・象など **8 種類の生き物** へと変身します —— **100% オフライン実行**。

<br />

[![3D Studio を今すぐ試す](https://img.shields.io/badge/3D_Studio_を試す-インストール不要-0E7C66?style=for-the-badge&logo=googlechrome&logoColor=white)](https://noizai.github.io/universal-throat/)
&nbsp;
[![映像を再生](https://img.shields.io/badge/映像を再生-音声オン-C4452D?style=for-the-badge&logo=youtube&logoColor=white)](https://storage.googleapis.com/noiz_video_public/universal-throat/Universal-Throat-Atlas-Web.mp4)
&nbsp;
[![クイックスタート](https://img.shields.io/badge/クイックスタート-CLI_%26_Web-181715?style=for-the-badge&logo=rust&logoColor=white)](#quick-start)
&nbsp;
[![REST API](https://img.shields.io/badge/REST_API-OpenAI_互換-3A5BC7?style=for-the-badge&logo=fastapi&logoColor=white)](#rest-api)

<br />

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/kpi-strip-ja-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/kpi-strip-ja-light.svg" />
  <img alt="Universal Throat 主要指標：UTMOSv2 3.693、Seed-TTS 英語 2.09% norm WER、約 700 B 音声クローン、オーディオスレッド 0 B 確保、54.6 MB オフライン" src="assets/kpi-strip-ja-light.svg" width="100%" />
</picture>

</div>

---

<a id="live-preview"></a>
## リアルタイム 3D 物理気道

現代の TTS は声を波形や離散トークンの統計分布として扱い、巨大なサーバーを必要とし、未知の音素や極端なピッチ遷移、人間以外の声道に直面すると破綻します。**Universal Throat** は **器官そのもの** —— 肺、動的ジッパー声門または鳥類の双声鳴管（シリンックス）、軟組織の咽頭・口腔壁、側腔、舌、顎、唇 —— を、ヒープ確保ゼロの **96–192 kHz 分岐スタガードグリッド FDTD 気道** でリアルタイムに決定論的に解きます。

<table>
  <tr>
    <td width="50%" align="center">
      <a href="https://noizai.github.io/universal-throat/">
        <img src="assets/demo-ct-airway.gif" alt="リアルタイム 3D CT 半透明声道と FDTD 気流シミュレーション" width="100%" />
      </a>
      <br />
      <strong>リアルタイム 3D CT 声道 &amp; 気流粒子</strong><br />
      <sub>舌の立体運動、半透明 CT 気道、空力粒子 —— 録音サンプルゼロ。</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://noizai.github.io/universal-throat/">
        <img src="assets/demo-13-parts.gif" alt="13 連成解剖構造とリアルタイム筋電・音響テレメトリ" width="100%" />
      </a>
      <br />
      <strong>13 連成解剖構造 &amp; ライブ EMG テレメトリ</strong><br />
      <sub>梨状陥凹・喉頭蓋谷・蝶形骨洞・脳神経・リアルタイム F0 / F1 / F2。</sub>
    </td>
  </tr>
</table>

> [!TIP]
> **ワンクリックで今すぐ体験（インストール不要 · 100% オフライン WebGPU / WASM）：**
> [**発話 & 5 秒マイククローン**](https://noizai.github.io/universal-throat/?mode=speak) ·
> [**純物理 FDTD ビートボックス**](https://noizai.github.io/universal-throat/?mode=beatbox) ·
> [**8 種の生物声道**](https://noizai.github.io/universal-throat/?mode=bestiary)

---

<a id="modalities"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/bento-modalities-ja-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/bento-modalities-ja-light.svg" />
  <img alt="Universal Throat 6 つのモダリティ：発話、音声クローン、歌唱、ビートボックス、3D Studio & DAW、異種生物" src="assets/bento-modalities-ja-light.svg" width="100%" />
</picture>

---

<a id="species"></a>
## 人間を超えて：8 種の生き物を純物理で解く

音は記憶された人間波形ではなく CGS 流体力学と気道形状から直接生まれるため、器官の構造を変えるだけで **鳥類の双声鳴管（シリンックス）**、**象の長鼻**、**ウシガエルの鳴嚢**、**ウェッデルアザラシの下降チャープ** まで 100% 純 FDTD で合成できます。

<div align="center">
  <a href="https://noizai.github.io/universal-throat/">
    <img src="assets/plate-species.jpg" alt="Plate II — 比較発声解剖図版：純 FDTD による 8 種の生き物（鳴禽、猫、アリゲーター、象、狼、ウシガエル、ヘラジカ、ウェッデルアザラシ）" width="100%" />
  </a>
</div>

---

<a id="benchmarks"></a>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-ja-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-ja-light.svg" />
  <img alt="Universal Throat ベンチマーク概要：UTMOSv2 3.693、Seed-TTS EN 2.09% norm WER、CHCL0003 16-0-0 全勝、97.2% Top-1 純物理音声クローン" src="assets/benchmarks-ja-light.svg" width="100%" />
</picture>

<br />

<details>
<summary><strong>詳細なベンチマーク表・音声クローン評価・エンジニアリング保証</strong></summary>

<br />

すべて 48 kHz の本番 Rust パイプライン（`CHCF0002` + `ProsodyBrainV6` + `CHSM0001` + `flags & 64` `SemGate` + `CHCV0008` `soup_v3_v4s500` + `EMOF0001-Gold` + ネイティブ ZH/JA キャビティ）でエンドツーエンド計測。**学習時の MOS/UTMOS/UTMOSv2 損失は厳密に 0.00**、評価リークゼロです。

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
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-ja-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/architecture-ja-light.svg" />
  <img alt="Universal Throat エンドツーエンド・アーキテクチャ：フロントエンド、96-192 kHz FDTD 物理コア & WebGPU キャビティ、ブラウザ/DAW/API サーフェス" src="assets/architecture-ja-light.svg" width="100%" />
</picture>

<br />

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
- `docs/` — 多言語ドキュメント（`docs/README_ZH.md`、`docs/README_JA.md`）とビジュアル資産（`docs/assets/`）
- `tools/api-server/` — OpenAI 互換 FastAPI REST サーバー（Swagger `/docs`）
- `tools/voice-clone/` — 純物理 87 次元音声クローンパイプライン、ネイティブ 24 kHz `CHCV8` ランタイム、ローカル HTTP サーバー
- `tools/prosody-server/` — オプションのローカル GPU 神経韻律サーバー（`EN`、`ZH`、`JA`）

</details>

---

<a id="v2"></a>
## v1 → v2 進化

5 年前の **v1** は、ブラックボックスと旧 PyTorch 1.9 環境、そして膨大な重みを通して、外側から声の輪郭をなぞる仕組みでした。  
現在の **v2** はその骨格をすべて作り直し、本物の喉を手に入れました —— 肺、声帯、舌、さらには鳴禽の双声鳴管までもが、ブラウザの中でリアルタイムに息をします。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/v1-to-v2-ja-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/v1-to-v2-ja-light.svg" />
  <img alt="Universal Throat v1 (2021) から v2 (2026) への進化比較" src="assets/v1-to-v2-ja-light.svg" width="100%" />
</picture>

> [!NOTE]
> **2021 年の旧 PyTorch v1 コードが必要な場合**：`v1-legacy` ブランチにそのまま保存されています（`git checkout v1-legacy`）。

---

<a id="quick-start"></a>
## クイックスタート

### 1. ローカルで 3D Studio を起動
Rust `wasm32-unknown-unknown` と [Bun](https://bun.sh) が必要です（インストール不要のオンライン版は **[noizai.github.io/universal-throat](https://noizai.github.io/universal-throat/)**）：

```bash
cd web && bun install && bun run dev   # http://127.0.0.1:5317
bun run test                           # Rust 68 スイート + WASM/UI 142 テスト
```

### 2. ネイティブ Rust CLI

```bash
cargo run --release -p chimera-cli -- render text "Every sound comes from air and geometry." --conformer --out speech.wav
cargo run --release -p chimera-cli -- render text "No samples. Just physics." --conformer --profile speaker.voice.json --out cloned.wav
cargo run --release -p chimera-cli -- render text "Pure physics." --out speech_raw.wav
```

<a id="rest-api"></a>
### 3. OpenAI 互換 REST API
インタラクティブな Swagger UI は `/docs` で利用可能です：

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

## 謝辞・ライセンス

> **謝辞：** 物理声道シンセシスの着想とオープンソースの礎を築いてくれた **[CHIMERA](https://github.com/jamesondh/chimera-vocal-synth)**（Jameson Hodge 氏）に心より感謝いたします。

ソースコードは **[MIT License](../LICENSE)** の下で公開されています。著作権保護された音声は一切保存・配布していません。  
サードパーティ資産ライセンス：[CMUdict](../web/public/data/CMUDICT-LICENSE.txt) · [Mandarin Pinyin](../web/public/data/MANDARIN-PINYIN-LICENSE.txt) · [OpenJTalk Dic](../web/public/data/OPENJTALK-DIC-LICENSE.txt) · [UD NLP](../web/public/data/NLP-UD-LICENSE.txt) · [BodyParts3D CT](../web/public/models/ATTRIBUTION.md) · `web/public/fonts/` · CC0 人体リグメッシュ。
