#!/usr/bin/env python3
"""Build self-contained HTML comparison gallery for Universal Throat Route A pure-physics."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parent.parent.parent
PANEL_PATH = REPO / "exp_phys/panel.json"
RUNS_DIR = REPO / "exp_phys/runs"
GALLERY_DIR = REPO / "exp_phys/web_gallery"
MEDIA_DIR = GALLERY_DIR / "media"

ARM_META = {
    "B0_pure_fdtd": {
        "label": "B0 Pure FDTD (Baseline)",
        "badge": "100% Pure Physics",
        "color": "#64748b",
        "note": "disable_cavity=true · stock unmodified parameters",
    },
    "RouteA_Iter1": {
        "label": "RouteA Iter1 (Pure FDTD)",
        "badge": "100% Pure Physics",
        "color": "#10b981",
        "note": "disable_cavity=true · Iter1 physical calibration (0 neural vocoder, 0 text leakage)",
    },
    "RouteA_Iter2_perc": {
        "label": "RouteA Iter2-Perc (Pure FDTD)",
        "badge": "100% 纯物理 · 48D 感知梯度+CMA-ES",
        "color": "#06b6d4",
        "note": "disable_cavity=true · WavLM+MR-STFT+Mel+LTAS+P2V+WER 优化（Track 2/3 快照）",
    },
    "RouteA_Iter2_v2gan": {
        "label": "RouteA Iter2-v2GAN (Pure FDTD)",
        "badge": "100% 纯物理 · 56D chimera_v2 + 在线对抗 GAN",
        "color": "#a855f7",
        "note": "disable_cavity=true · Track 5/6 (56D 器官+粘热损耗 + 双头在线对抗 disc_adv)",
    },
    "RouteA_Iter3_v3ssl": {
        "label": "RouteA Iter3-v3SSL (Pure FDTD)",
        "badge": "100% 纯物理 · chimera_v3 + disc_v3 三头对抗",
        "color": "#ec4899",
        "note": "disable_cavity=true · Track 7/8 (56D + srcDriftFix + MPD/Complex-MRD/WavLM-SSL 在线对抗)",
    },
    "RouteA_Iter4_v5": {
        "label": "RouteA Iter4-v5 (Pure FDTD)",
        "badge": "100% 纯物理 · chimera_v5 69D/73D + disc_v4 + 女声解封",
        "color": "#3b82f6",
        "note": "disable_cavity=true · Track 9b/10a (修复 Epilarynx/RLC/13.5kHz 低通/闭口守恒/高 OQ 反弹 + 48kHz hf48 监督 + UTMOSv2 底线)",
    },
    "RouteA_Iter5_turbo": {
        "label": "RouteA Iter5-TuRBO (Pure FDTD)",
        "badge": "100% 纯物理 · chimera_v5_fast TuRBO-Blocks + AbS/EnCodec-48k/Phone/CTC",
        "color": "#14b8a6",
        "note": "disable_cavity=true · Track 11b/12b (69D/73D 4 块 ARD-GP TuRBO + AbS/EnCodec-48k hf_mrd48/音素对齐/CTC + disc_v4；未触碰 held16 评测)",
    },
    "RouteA_v6_p2": {
        "label": "RouteA v6-P2 (Pure FDTD)",
        "badge": "100% 纯物理 · GlottisV6 + 双面积 A_V/A_L + 辐射对齐 + 低频基频修复",
        "color": "#22c55e",
        "note": "disable_cavity=true · chimera_v6_p2 (分离后部漏气 + C1 回卷 + 耗散耦合气声 + 双面积守恒运动边界 + 辐射对齐 + 8D LTAS 基频平衡修复)",
    },
    "RouteA_Iter2": {
        "label": "RouteA Iter2 (Pure FDTD+)",
        "badge": "100% 纯物理",
        "color": "#06b6d4",
        "note": "disable_cavity=true · upgraded physics / optimization",
    },
    "B_ref_chcv0008": {
        "label": "B_ref CHCV0008 (Red-Line Ref)",
        "badge": "Neural Resynth (Ref Only)",
        "color": "#f59e0b",
        "note": "disable_cavity=false · offline upper-bound reference ONLY (violates red lines)",
    },
}

BAND_NAMES = ["0_300", "300_1k", "1k_3k5", "3k5_8k", "8k_16k", "16k_24k"]
BAND_LABELS = ["0–300 Hz", "300–1k", "1k–3.5k", "3.5k–8k", "8k–16k", "16k–24k"]


def ensure_flac(run_id: str, split: str, item_id: str) -> str | None:
    wav_path = RUNS_DIR / run_id / split / f"{item_id}.wav"
    flac_path = MEDIA_DIR / run_id / split / f"{item_id}.flac"
    rel = f"media/{run_id}/{split}/{item_id}.flac"
    if flac_path.exists() and flac_path.stat().st_size > 1000:
        return rel
    if not wav_path.exists():
        return None
    flac_path.parent.mkdir(parents=True, exist_ok=True)
    x, sr = sf.read(str(wav_path), dtype="float32")
    x = np.clip(x, -1.0, 1.0)
    sf.write(str(flac_path), x, sr, format="FLAC", subtype="PCM_16")
    return rel


def fmt_delta(val: float, base: float, digits: int = 4, suffix: str = "") -> str:
    d = val - base
    cls = "pos" if d > 0 else ("neg" if d < 0 else "neu")
    return f'<span class="delta {cls}">{d:+.{digits}f}{suffix}</span>'


def fmt_wer_delta(val: float, base: float) -> str:
    d = (val - base) * 100.0
    cls = "pos" if d < 0 else ("neg" if d > 0 else "neu")
    return f'<span class="delta {cls}">{d:+.2f}pp</span>'


def fmt_lower_delta(val: float, base: float, digits: int = 4, suffix: str = "") -> str:
    d = val - base
    cls = "pos" if d < 0 else ("neg" if d > 0 else "neu")
    return f'<span class="delta {cls}">{d:+.{digits}f}{suffix}</span>'


def build_html(arms: list[str], extra_note: str = "") -> str:
    panel = json.loads(PANEL_PATH.read_text())
    metrics: dict[str, dict[str, Any]] = {}
    pg_metrics: dict[str, dict[str, Any]] = {}
    for arm in arms:
        mp = RUNS_DIR / arm / "metrics.json"
        if not mp.exists():
            raise FileNotFoundError(f"Missing metrics.json for arm {arm}: {mp}")
        metrics[arm] = json.loads(mp.read_text())
        pgp = RUNS_DIR / arm / "perceptual_gan.json"
        if pgp.exists():
            pg_metrics[arm] = json.loads(pgp.read_text())

    has_pg = len(pg_metrics) == len(arms)

    # Convert all WAVs to FLAC
    media_map: dict[tuple[str, str, str], str] = {}
    for arm in arms:
        for sp in ("dev16", "held16"):
            for it in panel[sp]:
                rel = ensure_flac(arm, sp, it["id"])
                if rel:
                    media_map[(arm, sp, it["id"])] = rel

    base_arm = arms[0]
    cfg_blocks = []
    for cfg_arm in ("RouteA_v6_p2", "RouteA_Iter5_turbo", "RouteA_Iter4_v5", "RouteA_Iter3_v3ssl", "RouteA_Iter2_v2gan", "RouteA_Iter2_perc", "RouteA_Iter1"):
        if cfg_arm in metrics and metrics[cfg_arm].get("config"):
            cfg_json = html.escape(json.dumps(metrics[cfg_arm]["config"], indent=2, ensure_ascii=False))
            cfg_blocks.append(f"""
        <details class="cfg-box">
          <summary>查看 {html.escape(cfg_arm)} 完整纯物理参数（<code>disable_cavity: true</code>，零神经声码器，零文本泄漏）</summary>
          <pre>{cfg_json}</pre>
        </details>""")
    cfg_html = "\n".join(cfg_blocks)

    # Scoreboard per split
    score_sections = []
    for sp, sp_title in [
        ("held16", "未见测试集 — held16（16 条：8 男 + 8 女，调参期间严格从未接触）"),
        ("dev16", "调参集 — dev16（16 条：8 男 + 8 女）"),
    ]:
        rows_html = []
        base_sum = metrics[base_arm]["splits"][sp]["summary"]
        base_pg = pg_metrics[base_arm]["splits"][sp]["summary"] if has_pg else None
        for arm in arms:
            if sp not in metrics[arm]["splits"]:
                continue
            s = metrics[arm]["splits"][sp]["summary"]
            meta = ARM_META.get(arm, {"label": arm, "badge": "Run", "color": "#38bdf8", "note": ""})
            is_base = arm == base_arm
            a, m, f = s["all"], s["male"], s["female"]
            ba, bm, bf = base_sum["all"], base_sum["male"], base_sum["female"]
            d_all = "" if is_base else fmt_delta(a["utmosv2"], ba["utmosv2"])
            d_wer = "" if is_base else fmt_wer_delta(a["wer_corpus"], ba["wer_corpus"])
            if has_pg and base_pg is not None:
                pa, pm, pf = pg_metrics[arm]["splits"][sp]["summary"]["all"], pg_metrics[arm]["splits"][sp]["summary"]["male"], pg_metrics[arm]["splits"][sp]["summary"]["female"]
                bpa = base_pg["all"]
                d_lp = "" if is_base else fmt_lower_delta(pa["loss_perc"], bpa["loss_perc"])
                d_gan = "" if is_base else fmt_delta(pa["gan_avg"], bpa["gan_avg"], 3)
                d_ltas = "" if is_base else fmt_lower_delta(pa["ltas_l1"], bpa["ltas_l1"], 2, " dB")
                rows_html.append(f"""
              <tr>
                <td>
                  <div class="arm-name"><span class="dot" style="background:{meta['color']}"></span>{html.escape(meta['label'])}</div>
                  <div class="arm-sub">{html.escape(meta['badge'])}</div>
                </td>
                <td class="num"><b>{pa['loss_perc']:.4f}</b><br>{d_lp}<div class="muted">M {pm['loss_perc']:.3f} · F {pf['loss_perc']:.3f}</div></td>
                <td class="num"><b>{pa['gan_avg']:+.3f}</b><br>{d_gan}<div class="muted">MPD {pa['mpd_logit']:+.2f} · MRD {pa['mrd_logit']:+.2f}</div></td>
                <td class="num">{pm['mpd_logit']:+.3f} / {pf['mpd_logit']:+.3f}<div class="muted">M / F MPD</div></td>
                <td class="num">{pa['ltas_l1']:.2f} dB<br>{d_ltas}</td>
                <td class="num">{pa['p2v_pred']:.2f} dB</td>
                <td class="num">{a['wer_corpus']*100:.2f}% <span class="muted">({a['wer_errs']}/{a['wer_words']})</span><br>{d_wer}</td>
                <td class="num">{a['utmosv2']:.4f}<br>{d_all}</td>
              </tr>""")
            else:
                d_m = "" if is_base else fmt_delta(m["utmosv2"], bm["utmosv2"])
                d_f = "" if is_base else fmt_delta(f["utmosv2"], bf["utmosv2"])
                rows_html.append(f"""
              <tr>
                <td>
                  <div class="arm-name"><span class="dot" style="background:{meta['color']}"></span>{html.escape(meta['label'])}</div>
                  <div class="arm-sub">{html.escape(meta['badge'])}</div>
                </td>
                <td class="num"><b>{a['utmosv2']:.4f}</b><br>{d_all}</td>
                <td class="num">{m['utmosv2']:.4f}<br>{d_m}</td>
                <td class="num">{f['utmosv2']:.4f}<br>{d_f}</td>
                <td class="num">{a['wer_corpus']*100:.2f}% <span class="muted">({a['wer_errs']}/{a['wer_words']})</span><br>{d_wer}</td>
                <td class="num">{a['crest_db']:.2f} dB</td>
                <td class="num">{a['tilt_db']:.2f} dB</td>
                <td class="num">{a['sfm_0k5_4k']:.4f}</td>
              </tr>""")

        # 6-band LTAS table
        band_rows = []
        for arm in arms:
            if sp not in metrics[arm]["splits"]:
                continue
            a = metrics[arm]["splits"][sp]["summary"]["all"]
            meta = ARM_META.get(arm, {"label": arm, "color": "#38bdf8"})
            tds = "".join(f'<td class="num">{a["band_db"][bn]:.2f}</td>' for bn in BAND_NAMES)
            band_rows.append(
                f'<tr><td><span class="dot" style="background:{meta["color"]}"></span>{html.escape(meta["label"])}</td>{tds}</tr>'
            )

        thead_html = (
            """<tr>
                  <th>系统</th>
                  <th class="num">感知 Loss (↓)</th>
                  <th class="num">真实人声 GAN (↑)</th>
                  <th class="num">MPD 周期 (↑)</th>
                  <th class="num">LTAS 误差 (↓)</th>
                  <th class="num">峰谷差 P2V</th>
                  <th class="num">Whisper WER (↓)</th>
                  <th class="num">DET-UV2 (辅助)</th>
                </tr>"""
            if has_pg
            else """<tr>
                  <th>System</th>
                  <th class="num">DET-UV2 All</th>
                  <th class="num">Male</th>
                  <th class="num">Female</th>
                  <th class="num">Whisper WER</th>
                  <th class="num">Crest</th>
                  <th class="num">Tilt</th>
                  <th class="num">SFM (0.5–4k)</th>
                </tr>"""
        )

        score_sections.append(f"""
        <section class="panel">
          <h2>{html.escape(sp_title)}</h2>
          <div class="table-wrap">
            <table>
              <thead>{thead_html}</thead>
              <tbody>{''.join(rows_html)}</tbody>
            </table>
          </div>
          <details class="ltas-box">
            <summary>6 频段相对 LTAS 能量（dB re 总有效功率，{sp}）</summary>
            <div class="table-wrap">
              <table>
                <thead><tr><th>系统</th>{''.join(f'<th class="num">{bl}</th>' for bl in BAND_LABELS)}</tr></thead>
                <tbody>{''.join(band_rows)}</tbody>
              </table>
            </div>
          </details>
        </section>""")

    # Per-utterance cards
    cats = sorted({it["cat"] for sp in ("dev16", "held16") for it in panel[sp]})
    cards_html = []
    for sp in ("held16", "dev16"):
        by_arm_item = {
            arm: {r["id"]: r for r in metrics[arm]["splits"][sp]["items"]}
            for arm in arms
            if sp in metrics[arm]["splits"]
        }
        by_arm_pg = {
            arm: {r["id"]: r for r in pg_metrics[arm]["splits"][sp]["items"]}
            for arm in arms
            if has_pg and sp in pg_metrics[arm]["splits"]
        }
        for it in panel[sp]:
            uid = it["id"]
            arm_blocks = []
            for arm in arms:
                r = by_arm_item.get(arm, {}).get(uid)
                rel = media_map.get((arm, sp, uid))
                if not r or not rel:
                    continue
                pg_r = by_arm_pg.get(arm, {}).get(uid)
                meta = ARM_META.get(arm, {"label": arm, "color": "#38bdf8", "badge": ""})
                w = r.get("whisper", {})
                hyp = html.escape(w.get("hyp", ""))
                wer_txt = f"{w.get('wer', 0)*100:.1f}%" if w else "—"
                if pg_r:
                    pills_html = (
                        f'<span class="pill" title="Perceptual Loss (↓)">Loss <b>{pg_r["loss_perc"]:.3f}</b></span>'
                        f'<span class="pill" title="MPD={pg_r["mpd_logit"]:+.3f} MRD={pg_r["mrd_logit"]:+.3f}">GAN <b>{pg_r["gan_avg"]:+.2f}</b></span>'
                        f'<span class="pill">WER {wer_txt}</span>'
                        f'<span class="pill muted">UV2 {r["utmosv2"]:.2f}</span>'
                    )
                else:
                    pills_html = (
                        f'<span class="pill">UV2 <b>{r["utmosv2"]:.3f}</b></span>'
                        f'<span class="pill">WER {wer_txt}</span>'
                    )
                arm_blocks.append(f"""
                <div class="arm-card" style="border-top:3px solid {meta['color']}">
                  <div class="arm-card-head">
                    <span class="arm-card-title">{html.escape(meta['label'])}</span>
                    {pills_html}
                  </div>
                  <audio controls preload="none" src="{rel}"></audio>
                  <div class="hyp" title="Whisper 转写">{hyp}</div>
                </div>""")
            cards_html.append(f"""
            <article class="utt-card" data-split="{sp}" data-body="{it['body']}" data-cat="{it['cat']}">
              <div class="utt-head">
                <span class="tag tag-{sp}">{sp}</span>
                <span class="tag tag-{it['body']}">{it['body']}</span>
                <span class="tag tag-cat">{html.escape(it['cat'])}</span>
                <span class="utt-id">{html.escape(uid)}</span>
              </div>
              <p class="ref-text">“{html.escape(it['text'])}”</p>
              <div class="arm-grid">{''.join(arm_blocks)}</div>
            </article>""")

    cat_opts = "".join(f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in cats)
    extra_banner = f'<p class="note-banner">{html.escape(extra_note)}</p>' if extra_note else ""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Universal Throat — Route A Pure-Physics A/B Gallery</title>
<style>
  :root {{
    --bg: #0b1120; --surface: #111827; --surface2: #1e293b; --border: #26334a;
    --text: #e2e8f0; --muted: #94a3b8; --pos: #34d399; --neg: #fb7185; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}
  .wrap {{ max-width: 1320px; margin: 0 auto; padding: 24px 18px 60px; }}
  header h1 {{ margin: 0 0 6px; font-size: 1.65rem; letter-spacing: -0.02em; }}
  header p {{ margin: 0; color: var(--muted); font-size: 0.94rem; }}
  .note-banner {{ margin-top: 10px; padding: 10px 14px; background: rgba(56,189,248,0.1); border: 1px solid rgba(56,189,248,0.3); border-radius: 10px; font-size: 0.88rem; color: #bae6fd; }}
  .panel {{ margin-top: 22px; background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }}
  .panel h2 {{ margin: 0 0 12px; font-size: 1.05rem; color: #f8fafc; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ text-align: left; color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .arm-name {{ font-weight: 600; display: flex; align-items: center; gap: 8px; }}
  .arm-sub {{ font-size: 0.78rem; color: var(--muted); margin-left: 18px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
  .delta {{ font-size: 0.78rem; font-weight: 600; }}
  .delta.pos {{ color: var(--pos); }}
  .delta.neg {{ color: var(--neg); }}
  .delta.neu {{ color: var(--muted); }}
  .muted {{ color: var(--muted); font-size: 0.8rem; }}
  details {{ margin-top: 12px; background: rgba(15,23,42,0.7); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; }}
  summary {{ cursor: pointer; font-size: 0.86rem; color: var(--accent); font-weight: 500; }}
  pre {{ margin: 10px 0 0; overflow-x: auto; font-size: 0.82rem; color: #cbd5e1; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 22px 0 14px; padding: 12px 14px; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; }}
  .controls label {{ font-size: 0.82rem; color: var(--muted); display: flex; align-items: center; gap: 6px; }}
  select, button {{ background: var(--surface2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 0.84rem; }}
  button {{ cursor: pointer; }}
  button:hover {{ border-color: var(--accent); }}
  .utt-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 16px; margin-bottom: 14px; }}
  .utt-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 6px; }}
  .tag {{ font-size: 0.74rem; padding: 2px 8px; border-radius: 999px; font-weight: 600; text-transform: uppercase; }}
  .tag-held16 {{ background: rgba(16,185,129,0.16); color: #6ee7b7; }}
  .tag-dev16 {{ background: rgba(56,189,248,0.16); color: #7dd3fc; }}
  .tag-male {{ background: rgba(99,102,241,0.18); color: #a5b4fc; }}
  .tag-female {{ background: rgba(244,114,182,0.18); color: #f9a8d4; }}
  .tag-cat {{ background: var(--surface2); color: var(--muted); }}
  .utt-id {{ font-family: ui-monospace, monospace; font-size: 0.8rem; color: var(--muted); margin-left: auto; }}
  .ref-text {{ margin: 4px 0 12px; font-size: 1rem; color: #f1f5f9; }}
  .arm-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }}
  .arm-card {{ background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }}
  .arm-card-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 8px; }}
  .arm-card-title {{ font-size: 0.82rem; font-weight: 600; margin-right: auto; }}
  .pill {{ font-size: 0.75rem; background: var(--surface2); padding: 2px 7px; border-radius: 6px; color: #cbd5e1; font-variant-numeric: tabular-nums; }}
  audio {{ width: 100%; height: 34px; }}
  .hyp {{ margin-top: 6px; font-size: 0.78rem; color: var(--muted); font-style: italic; }}
  .hidden {{ display: none !important; }}
  .count {{ margin-left: auto; font-size: 0.82rem; color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Universal Throat — 纯物理发声（Route A）多版本对比</h1>
    <p>100% 纯物理 FDTD 合成（<code>disable_cavity: true</code>，零神经声码器，零文本/音素泄露），对比基线 <code>B0</code>、<code>Iter1</code>（UTMOSv2）、<code>Iter2-Perc</code>（48D 感知梯度+CMA-ES）以及离线神经参考 <code>CHCV0008</code>（仅作上限参考）。</p>
    {extra_banner}
  </header>

  {''.join(score_sections)}
  {cfg_html}

  <div class="controls">
    <label>Split
      <select id="f-split"><option value="all">All (32)</option><option value="held16">held16 (unseen 16)</option><option value="dev16">dev16 (tuning 16)</option></select>
    </label>
    <label>Voice
      <select id="f-body"><option value="all">All</option><option value="male">Male</option><option value="female">Female</option></select>
    </label>
    <label>Category
      <select id="f-cat"><option value="all">All</option>{cat_opts}</select>
    </label>
    <button id="btn-stop" type="button">Stop all audio</button>
    <span class="count" id="shown-count"></span>
  </div>

  <main id="cards">{''.join(cards_html)}</main>
</div>
<script>
  const cards = [...document.querySelectorAll('.utt-card')];
  const fSplit = document.getElementById('f-split');
  const fBody = document.getElementById('f-body');
  const fCat = document.getElementById('f-cat');
  const countEl = document.getElementById('shown-count');

  function applyFilters() {{
    let n = 0;
    for (const c of cards) {{
      const ok = (fSplit.value === 'all' || c.dataset.split === fSplit.value)
              && (fBody.value === 'all' || c.dataset.body === fBody.value)
              && (fCat.value === 'all' || c.dataset.cat === fCat.value);
      c.classList.toggle('hidden', !ok);
      if (ok) n++;
    }}
    countEl.textContent = `Showing ${{n}} / ${{cards.length}} utterances`;
  }}
  [fSplit, fBody, fCat].forEach(el => el.addEventListener('change', applyFilters));
  document.addEventListener('play', e => {{
    if (e.target.tagName !== 'AUDIO') return;
    document.querySelectorAll('audio').forEach(a => {{ if (a !== e.target) a.pause(); }});
  }}, true);
  document.getElementById('btn-stop').addEventListener('click', () => {{
    document.querySelectorAll('audio').forEach(a => {{ a.pause(); a.currentTime = 0; }});
  }});
  applyFilters();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="B0_pure_fdtd,RouteA_Iter1,B_ref_chcv0008")
    ap.add_argument("--extra-arm", action="append", default=[])
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for ea in args.extra_arm:
        if ea not in arms:
            if "B_ref_chcv0008" in arms:
                arms.insert(arms.index("B_ref_chcv0008"), ea)
            else:
                arms.append(ea)
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    out = GALLERY_DIR / "index.html"
    out.write_text(build_html(arms, extra_note=args.note), encoding="utf-8")
    print(f"Built gallery: {out} ({out.stat().st_size} bytes), arms={arms}")


if __name__ == "__main__":
    main()
