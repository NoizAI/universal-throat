#!/usr/bin/env python3
"""Blind multimodal speech-quality & physical-defect audit via `gpt-6.3-astra`.

Modeled directly on `/mnt/noiz-code/pengjun/yue2-duration-exp-20261224/run_astra_bo4_audit.py`.
Muxes anonymous A/B(/C) 48 kHz WAVs into black-frame MP4s with randomized mapping per case,
runs `codex exec -m gpt-6.3-astra -c model_reasoning_effort=max`, and verifies `events.jsonl`
confirms `video_view` succeeded with audio on every candidate.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import secrets
import statistics
import subprocess
import time
from pathlib import Path

FFMPEG = "/var/tmp/blind-10s-4way-20261223/av/ffmpeg"
CODEX = "/usr/local/bin/codex"
REPO = Path("/mnt/noiz-code/pengjun/universal-throat")

DIMS = ["naturalness", "timbre_realism", "intelligibility_articulation", "artifact_freedom", "overall"]
WIN_DIMS = ["naturalness", "timbre_realism", "intelligibility_articulation", "artifact_freedom"]


def build_schema(path: Path, letters: list[str]) -> Path:
    n = len(letters)
    entry = {
        "type": "object",
        "additionalProperties": False,
        "required": [*DIMS, "brief_note"],
        "properties": {
            **{d: {"type": "number", "minimum": 1, "maximum": 5} for d in DIMS},
            "brief_note": {"type": "string"},
        },
    }
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["case_id", "candidates", "ranking", "winner_by_dim", "physical_defect_diagnosis"],
        "properties": {
            "case_id": {"type": "string"},
            "candidates": {
                "type": "object",
                "additionalProperties": False,
                "required": letters,
                "properties": {let: entry for let in letters},
            },
            "ranking": {
                "type": "array",
                "minItems": n,
                "maxItems": n,
                "items": {"type": "string", "enum": letters},
            },
            "winner_by_dim": {
                "type": "object",
                "additionalProperties": False,
                "required": WIN_DIMS,
                "properties": {d: {"type": "string", "enum": letters} for d in WIN_DIMS},
            },
            "physical_defect_diagnosis": {"type": "string"},
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2) + "\n")
    return path


def mux_case(case_dir: Path, mapping: dict[str, Path], letters: list[str]) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    for let in letters:
        src = mapping[let]
        assert src.is_file() and src.stat().st_size > 0, f"missing WAV: {src}"
        out = case_dir / f"{let}.mp4"
        if out.is_file() and out.stat().st_size > 0:
            continue
        tmp = case_dir / f"{let}.partial.mp4"
        cmd = [
            FFMPEG, "-v", "error", "-nostdin", "-y", "-threads", "2",
            "-f", "lavfi", "-i", "color=c=black:s=64x64:r=1",
            "-i", str(src),
            "-map", "0:v:0", "-map", "1:a:0", "-shortest",
            "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "1",
            "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart",
            str(tmp),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        tmp.replace(out)


def verify_events(events_path: Path, letters: list[str]) -> dict:
    refs = {}
    seen, heard = set(), set()
    view_ok = view_err = 0
    for line in events_path.read_text().splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if ev.get("type") != "item.completed":
            continue
        it = ev.get("item", {})
        tool = it.get("tool", "")
        if not any(k in tool for k in ("get_metadata", "video_view")):
            continue
        result = it.get("result") or {}
        args = it.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        if it.get("error") or it.get("status") == "failed" or result.get("isError") or result.get("is_error"):
            view_err += int("video_view" in tool)
            continue
        src = args.get("source_ref")
        let = Path(args.get("path") or src or "").stem
        data = result.get("structured_content") or result.get("structuredContent") or {}
        chunks = result.get("content") or []
        if "get_metadata" in tool:
            if not data and chunks:
                try:
                    data = json.loads(chunks[0].get("text", "{}"))
                except (ValueError, TypeError):
                    data = {}
            if data.get("source_ref") and let in letters:
                refs[data["source_ref"]] = let
            continue
        let = refs.get(src, let)
        if let not in letters:
            continue
        seen.add(let)
        view_ok += 1
        content = chunks
        if chunks and isinstance(chunks[0], dict) and "text" in chunks[0]:
            try:
                msg = json.loads(chunks[0]["text"])
                if isinstance(msg, dict) and "content" in msg:
                    content = msg["content"]
            except (ValueError, TypeError):
                pass
        kinds = {v.get("type") for v in content if isinstance(v, dict)}
        mimes = [str(v.get("mimeType") or v.get("mime_type") or "") for v in content if isinstance(v, dict)]
        if "audio" in kinds or any(m.startswith("audio/") for m in mimes):
            heard.add(let)
    if view_ok < len(letters) or sorted(seen) != letters or heard != set(letters):
        raise ValueError(f"incomplete audio view: view_ok={view_ok}, view_err={view_err}, seen={sorted(seen)}, heard={sorted(heard)}")
    return {"video_view_ok": view_ok, "video_view_err": view_err, "files_with_audio": len(heard)}


def validate_judgment(doc: dict, sid: str, letters: list[str]) -> None:
    assert isinstance(doc, dict)
    doc["case_id"] = sid
    assert len(doc.get("ranking", [])) == len(letters) and set(doc["ranking"]) == set(letters)
    cands = doc.get("candidates", {})
    assert set(cands) == set(letters)
    for let in letters:
        entry = cands[let]
        for d in DIMS:
            v = entry[d]
            assert isinstance(v, (int, float)) and 1 <= v <= 5
        assert isinstance(entry["brief_note"], str) and entry["brief_note"].strip()
    winners = doc.get("winner_by_dim", {})
    assert set(winners) == set(WIN_DIMS) and all(v in letters for v in winners.values())
    assert isinstance(doc.get("physical_defect_diagnosis"), str) and doc["physical_defect_diagnosis"].strip()


def judge_one(work_dir: Path, sid: str, text: str, letters: list[str], schema_path: Path) -> tuple[dict, dict]:
    case_dir = work_dir / "blind" / sid
    dest = work_dir / "judgments" / sid
    dest.mkdir(parents=True, exist_ok=True)
    out_json = dest / "judgment.json"
    ev_jsonl = dest / "events.jsonl"
    rec_json = dest / "verified.json"
    if rec_json.is_file() and out_json.is_file():
        return json.loads(out_json.read_text()), json.loads(rec_json.read_text())

    files_str = ", ".join(f"{l}.mp4" for l in letters)
    prompt = f"""You are a blind multimodal speech-acoustics evaluator auditing vocal-tract physical synthesis quality.
Stay inside the current directory containing {len(letters)} anonymous mono MP4 files: {files_str}.
The video stream is a static black placeholder — focus entirely on LISTENING to the speech audio.
Call video_understanding_video_view separately on EACH of {files_str} and listen carefully from start to end.
Do NOT inspect parent directories or try to guess system names.

Target English text:
"{text}"

Score each candidate from 1.0 to 5.0 (0.5 increments allowed) on:
- naturalness: humanlike prosody, phrasing, flow, breathing, onset/offset naturalness.
- timbre_realism: realistic human vocal-fold/glottal warmth vs synthetic buzz, hollow tube resonance, metallic comb-filtering, nasal honk, or thin/electronic timbre.
- intelligibility_articulation: clarity of vowels, sibilants (/s z sh f th/), stop bursts (/p t k b d g/), nasals, rhotics, and exact word accuracy.
- artifact_freedom: absence of metallic ringing, static/hiss bursts, harshness, clicks, warble, muffled bands, buzzing closures, or clipping.
- overall: holistic perceived speech quality.

Provide a strict ranking (best to worst) in ranking, one winner per dimension in winner_by_dim, concrete timestamped observations in each brief_note, and in physical_defect_diagnosis specifically diagnose the main acoustic/physical flaws separating the candidates (e.g. buzzy periodic glottis, hollow 500-1000 Hz resonance, narrow ringing formants, sparse comb-filter reverb, harsh/muted sibilants, unconvincing stop releases, breathy hiss, or stiff phrase endings). Set case_id to "{sid}"."""

    last_err = None
    for attempt in range(1, 3):
        t0 = time.monotonic()
        try:
            a_dir = work_dir / "attempts" / sid / str(attempt)
            a_dir.mkdir(parents=True, exist_ok=True)
            a_out = a_dir / "judgment.json"
            a_ev = a_dir / "events.jsonl"
            a_err = a_dir / "stderr"
            cmd = [
                CODEX, "exec", "--ephemeral", "--skip-git-repo-check",
                "-s", "read-only",
                "-m", "gpt-6.3-astra",
                "-c", "model_reasoning_effort=max",
                "-C", str(case_dir),
                "--output-schema", str(schema_path),
                "--json",
                "-o", str(a_out),
                prompt,
            ]
            with a_ev.open("wb") as fev, a_err.open("wb") as ferr:
                subprocess.run(cmd, stdout=fev, stderr=ferr, cwd=case_dir, check=True, timeout=600)
            doc = json.loads(a_out.read_text())
            validate_judgment(doc, sid, letters)
            ev_stats = verify_events(a_ev, letters)
            rec = {"case_id": sid, "attempt": attempt, "seconds": round(time.monotonic() - t0, 1), **ev_stats}
            out_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
            ev_jsonl.write_bytes(a_ev.read_bytes())
            rec_json.write_text(json.dumps(rec, indent=2) + "\n")
            print(f"[ASTRA OK] {sid} ({rec['seconds']}s) rank={doc['ranking']} {ev_stats}", flush=True)
            return doc, rec
        except Exception as exc:
            last_err = repr(exc)
            print(f"[ASTRA RETRY] {sid} attempt={attempt} err={last_err}", flush=True)
    raise RuntimeError(f"Astra audit failed for {sid}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-id", required=True)
    ap.add_argument("--split", required=True, choices=["dev16", "held16"])
    ap.add_argument("--case-ids", required=True, help="Comma-separated utterance IDs")
    ap.add_argument("--arms", required=True, help="Comma-separated name=wav_dir pairs")
    ap.add_argument("--max-workers", type=int, default=3)
    ap.add_argument("--panel", type=Path, default=REPO / "exp_phys/panel.json")
    args = ap.parse_args()

    panel = json.loads(args.panel.read_text())
    text_by_id = {it["id"]: it["text"] for it in panel[args.split]}
    case_ids = [s.strip() for s in args.case_ids.split(",") if s.strip()]
    arm_specs: list[tuple[str, Path]] = []
    for tok in args.arms.split(","):
        name, d = tok.split("=", 1)
        arm_specs.append((name.strip(), Path(d.strip())))
    arm_names = [a for a, _ in arm_specs]
    arm_dirs = dict(arm_specs)
    letters = [chr(ord("A") + i) for i in range(len(arm_names))]

    work_dir = Path("/var/tmp/ut-astra") / args.audit_id
    out_summary = REPO / "exp_phys/astra" / f"{args.audit_id}.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    key_path = work_dir / "key.json"
    schema_path = build_schema(work_dir / "schema.json", letters)

    if key_path.exists():
        key = json.loads(key_path.read_text())
    else:
        work_dir.mkdir(parents=True, exist_ok=True)
        rng = secrets.SystemRandom()
        key = {sid: dict(zip(letters, rng.sample(arm_names, len(arm_names)))) for sid in case_ids}
        key_path.write_text(json.dumps(key, indent=2) + "\n")

    for sid in case_ids:
        wav_map = {let: arm_dirs[key[sid][let]] / f"{sid}.wav" for let in letters}
        mux_case(work_dir / "blind" / sid, wav_map, letters)

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futs = {ex.submit(judge_one, work_dir, sid, text_by_id[sid], letters, schema_path): sid for sid in case_ids}
        for fut in concurrent.futures.as_completed(futs):
            sid = futs[fut]
            results[sid] = fut.result()

    cases_unblinded = []
    for sid in case_ids:
        mp = key[sid]
        doc, rec = results[sid]
        ranks = {mp[l]: i + 1 for i, l in enumerate(doc["ranking"])}
        scores = {mp[l]: doc["candidates"][l] for l in letters}
        winners = {d: mp[l] for d, l in doc["winner_by_dim"].items()}
        cases_unblinded.append({
            "case_id": sid,
            "mapping": mp,
            "ranks": ranks,
            "winners": winners,
            "scores": scores,
            "physical_defect_diagnosis": doc["physical_defect_diagnosis"],
            "verification": rec,
        })

    table = {}
    for arm in arm_names:
        rs = [c["ranks"][arm] for c in cases_unblinded]
        table[arm] = {
            "n": len(rs),
            "mean_rank": round(statistics.mean(rs), 3),
            "wins_1st": rs.count(1),
            "mean_scores": {d: round(statistics.mean(c["scores"][arm][d] for c in cases_unblinded), 3) for d in DIMS},
            "dim_wins": {d: sum(c["winners"][d] == arm for c in cases_unblinded) for d in WIN_DIMS},
            "pairwise_wins": {
                o: sum(c["ranks"][arm] < c["ranks"][o] for c in cases_unblinded) if o != arm else None
                for o in arm_names
            },
        }

    summary = {
        "audit_id": args.audit_id,
        "judge_model": "gpt-6.3-astra",
        "reasoning_effort": "max",
        "split": args.split,
        "arms": arm_names,
        "summary": table,
        "cases": cases_unblinded,
    }
    out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved Astra summary: {out_summary}", flush=True)
    for arm, st in table.items():
        ms = st["mean_scores"]
        print(
            f"  {arm:20s} rank={st['mean_rank']:.2f} 1st={st['wins_1st']}/{st['n']} "
            f"nat={ms['naturalness']:.2f} timb={ms['timbre_realism']:.2f} "
            f"int={ms['intelligibility_articulation']:.2f} artf={ms['artifact_freedom']:.2f} "
            f"ov={ms['overall']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
