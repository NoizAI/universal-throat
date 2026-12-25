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
            "-f", "lavfi", "-i", "color=c=black:s=64x64:r=2",
            "-i", str(src),
            "-map", "0:v:0", "-map", "1:a:0", "-shortest",
            "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
            "-af", "apad=whole_dur=1.6",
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
    prompt = f"""You are a blind multimodal speech-acoustics evaluator auditing speech synthesis quality.
Stay inside the current directory containing {len(letters)} anonymous mono MP4 files: {files_str}.
The video stream is a static black placeholder — focus entirely on LISTENING to the speech audio.
Call video_understanding_video_view separately on EACH of {files_str} and listen carefully from start to end.
Do NOT inspect parent directories or try to guess system names.

Target English text:
"{text}"

First, determine your strict preference `ranking` (best to worst), `winner_by_dim`, and independent 1.0 to 5.0 scores (0.5 increments allowed) solely from perceived natural human speech quality:
- naturalness: humanlike prosody, phrasing, flow, breathing, onset/offset naturalness.
- timbre_realism: naturalness and realism of the human vocal timbre vs unnatural or synthetic coloration.
- intelligibility_articulation: clarity of speech sounds and exact word accuracy.
- artifact_freedom: cleanliness vs audible artifacts or distortion.
- overall: holistic perceived speech quality.

Only AFTER deciding your ranking and scores, write open-ended `brief_note` (with timestamped observations) and `physical_defect_diagnosis` describing ONLY the acoustic differences or flaws you genuinely heard, without assuming any particular artifact or frequency band is present. Set case_id to "{sid}"."""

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


def audit_slot_bias(json_path: Path) -> None:
    d = json.loads(json_path.read_text())
    cases = d.get("cases", [])
    if not cases:
        print(f"No cases in {json_path}")
        return
    # Detect dual-order vs single-order cases
    sub_cases = []
    if "ab" in cases[0] and "ba" in cases[0]:
        for c in cases:
            sub_cases.append(c["ab"])
            sub_cases.append(c["ba"])
        print(f"=== Slot-Bias Audit (DUAL-ORDER): {json_path.name} (utterances={len(cases)}, sub_cases={len(sub_cases)}) ===")
        cw = d.get("summary", {})
        print(f"  Consistent wins: " + ", ".join(f"{a}={cw[a].get('consistent_wins', '?')}" for a in d.get("arms", [])) + f", position_ties={d.get('position_ties', '?')}")
    else:
        sub_cases = cases
        print(f"=== Slot-Bias Audit (SINGLE-ORDER): {json_path.name} (n={len(sub_cases)}, arms={d.get('arms')}) ===")

    letters = sorted(sub_cases[0]["mapping"].keys())
    slot_ranks: dict[str, list[int]] = {l: [] for l in letters}
    slot_wins: dict[str, int] = {l: 0 for l in letters}
    slot_ov: dict[str, list[float]] = {l: [] for l in letters}
    later_wins = 0
    total_pairs = 0
    for c in sub_cases:
        mp = c["mapping"]
        for l, arm in mp.items():
            rk = c["ranks"][arm]
            slot_ranks[l].append(rk)
            if rk == 1:
                slot_wins[l] += 1
            slot_ov[l].append(float(c["scores"][arm]["overall"]))
        for i, l1 in enumerate(letters):
            for l2 in letters[i + 1 :]:
                total_pairs += 1
                if c["ranks"][mp[l2]] < c["ranks"][mp[l1]]:
                    later_wins += 1
    for l in letters:
        print(
            f"  Slot {l}: mean_rank={statistics.mean(slot_ranks[l]):.2f} | "
            f"1st={slot_wins[l]}/{len(sub_cases)} | mean_ov={statistics.mean(slot_ov[l]):.3f}"
        )
    if total_pairs:
        print(f"  Later-slot > Earlier-slot: {later_wins}/{total_pairs} ({100.0 * later_wins / total_pairs:.1f}%)")
    if len(letters) == 2:
        diff = statistics.mean(slot_ov[letters[1]]) - statistics.mean(slot_ov[letters[0]])
        print(f"  Slot {letters[1]} - Slot {letters[0]} overall: {diff:+.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-slot-bias", type=Path, default=None, help="Audit an existing summary JSON for slot/recency bias and exit")
    ap.add_argument("--audit-id", default=None)
    ap.add_argument("--split", default=None, choices=["dev16", "held16", "dev48", "held64"])
    ap.add_argument("--case-ids", default=None, help="Comma-separated utterance IDs")
    ap.add_argument("--arms", default=None, help="Comma-separated name=wav_dir pairs")
    ap.add_argument("--max-workers", type=int, default=3)
    ap.add_argument("--panel", type=Path, default=REPO / "exp_phys/panel.json")
    dual_grp = ap.add_mutually_exclusive_group()
    dual_grp.add_argument("--dual-order", dest="dual_order", action="store_true", default=None, help="Run AB+BA dual-order consistency (default on for 2 arms)")
    dual_grp.add_argument("--no-dual-order", dest="dual_order", action="store_false", help="Disable dual-order consistency (single counterbalanced order)")
    args = ap.parse_args()

    if args.audit_slot_bias is not None:
        audit_slot_bias(args.audit_slot_bias)
        return

    for req in ("audit_id", "split", "case_ids", "arms"):
        if getattr(args, req) is None:
            ap.error(f"--{req.replace('_', '-')} is required unless --audit-slot-bias is set")

    panel = json.loads(args.panel.read_text())
    text_by_id = {it["id"]: it["text"] for it in panel[args.split]}
    body_by_id = {it["id"]: it.get("body", "unknown") for it in panel[args.split]}
    case_ids = [s.strip() for s in args.case_ids.split(",") if s.strip()]
    arm_specs: list[tuple[str, Path]] = []
    for tok in args.arms.split(","):
        name, d = tok.split("=", 1)
        arm_specs.append((name.strip(), Path(d.strip())))
    arm_names = [a for a, _ in arm_specs]
    arm_dirs = dict(arm_specs)
    letters = [chr(ord("A") + i) for i in range(len(arm_names))]

    use_dual_order = (len(arm_names) == 2) if args.dual_order is None else args.dual_order
    if use_dual_order and len(arm_names) != 2:
        ap.error("--dual-order is only supported for exactly 2 arms")

    work_dir = Path("/var/tmp/ut-astra") / args.audit_id
    out_summary = REPO / "exp_phys/astra" / f"{args.audit_id}.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    key_path = work_dir / "key.json"
    schema_path = build_schema(work_dir / "schema.json", letters)

    if use_dual_order:
        a0, a1 = arm_names[0], arm_names[1]
        if key_path.exists():
            key = json.loads(key_path.read_text())
        else:
            work_dir.mkdir(parents=True, exist_ok=True)
            key = {}
            for sid in case_ids:
                key[f"{sid}__ab"] = {"A": a0, "B": a1}
                key[f"{sid}__ba"] = {"A": a1, "B": a0}
            key_path.write_text(json.dumps(key, indent=2) + "\n")

        jobs: list[tuple[str, str]] = []
        for sid in case_ids:
            for sub_id in (f"{sid}__ab", f"{sid}__ba"):
                wav_map = {let: arm_dirs[key[sub_id][let]] / f"{sid}.wav" for let in letters}
                mux_case(work_dir / "blind" / sub_id, wav_map, letters)
                jobs.append((sub_id, sid))

        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            futs = {ex.submit(judge_one, work_dir, sub_id, text_by_id[sid], letters, schema_path): sub_id for sub_id, sid in jobs}
            for fut in concurrent.futures.as_completed(futs):
                sub_id = futs[fut]
                results[sub_id] = fut.result()

        def _unblind(sub_id: str) -> dict:
            mp = key[sub_id]
            doc, rec = results[sub_id]
            return {
                "sub_case_id": sub_id,
                "mapping": mp,
                "ranks": {mp[l]: i + 1 for i, l in enumerate(doc["ranking"])},
                "winners": {d: mp[l] for d, l in doc["winner_by_dim"].items()},
                "scores": {mp[l]: doc["candidates"][l] for l in letters},
                "physical_defect_diagnosis": doc["physical_defect_diagnosis"],
                "verification": rec,
            }

        cases_unblinded = []
        slot_a_wins = 0
        slot_b_wins = 0
        slot_a_ov: list[float] = []
        slot_b_ov: list[float] = []
        position_ties = 0
        consistent_counts = {a0: 0, a1: 0}

        for sid in case_ids:
            ab = _unblind(f"{sid}__ab")
            ba = _unblind(f"{sid}__ba")
            for sub in (ab, ba):
                mp = sub["mapping"]
                if sub["ranks"][mp["A"]] == 1:
                    slot_a_wins += 1
                else:
                    slot_b_wins += 1
                slot_a_ov.append(float(sub["scores"][mp["A"]]["overall"]))
                slot_b_ov.append(float(sub["scores"][mp["B"]]["overall"]))
            w_ab = a0 if ab["ranks"][a0] == 1 else a1
            w_ba = a0 if ba["ranks"][a0] == 1 else a1
            if w_ab == w_ba:
                cw = w_ab
                consistent_counts[cw] += 1
            else:
                cw = "tie_position_bias"
                position_ties += 1
            debiased_scores = {
                arm: {d: round(0.5 * (float(ab["scores"][arm][d]) + float(ba["scores"][arm][d])), 3) for d in DIMS}
                for arm in arm_names
            }
            cases_unblinded.append({
                "case_id": sid,
                "consistent_winner": cw,
                "debiased_scores": debiased_scores,
                "ab": ab,
                "ba": ba,
            })

        table = {}
        for arm in arm_names:
            other = a1 if arm == a0 else a0
            raw_ranks = [sub["ranks"][arm] for c in cases_unblinded for sub in (c["ab"], c["ba"])]
            table[arm] = {
                "n": len(case_ids),
                "consistent_wins": consistent_counts[arm],
                "consistent_win_rate": round(consistent_counts[arm] / max(1, len(case_ids)), 4),
                "raw_mean_rank": round(statistics.mean(raw_ranks), 3),
                "raw_wins_1st": raw_ranks.count(1),
                "debiased_mean_scores": {d: round(statistics.mean(c["debiased_scores"][arm][d] for c in cases_unblinded), 3) for d in DIMS},
                "consistent_pairwise_wins": {other: consistent_counts[arm], arm: None},
            }

        slot_bias = {
            "sub_cases": 2 * len(case_ids),
            "slot_a_wins": slot_a_wins,
            "slot_b_wins": slot_b_wins,
            "slot_b_minus_a_overall": round(statistics.mean(slot_b_ov) - statistics.mean(slot_a_ov), 4),
        }
        summary = {
            "audit_id": args.audit_id,
            "judge_model": "gpt-6.3-astra",
            "reasoning_effort": "max",
            "protocol": "ab_ba_dual_order_unprimed",
            "split": args.split,
            "arms": arm_names,
            "position_ties": position_ties,
            "slot_bias": slot_bias,
            "summary": table,
            "cases": cases_unblinded,
        }
        out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print(f"Saved dual-order Astra summary: {out_summary}", flush=True)
        print(f"  Slot bias: A={slot_a_wins}/{2*len(case_ids)} B={slot_b_wins}/{2*len(case_ids)} B-A={slot_bias['slot_b_minus_a_overall']:+.3f} | position_ties={position_ties}/{len(case_ids)}", flush=True)
        for arm, st in table.items():
            ms = st["debiased_mean_scores"]
            print(
                f"  {arm:20s} consistent={st['consistent_wins']}/{st['n']} "
                f"nat={ms['naturalness']:.2f} timb={ms['timbre_realism']:.2f} "
                f"int={ms['intelligibility_articulation']:.2f} artf={ms['artifact_freedom']:.2f} "
                f"ov={ms['overall']:.2f}",
                flush=True,
            )
        return

    if key_path.exists():
        key = json.loads(key_path.read_text())
    else:
        work_dir.mkdir(parents=True, exist_ok=True)
        rng = secrets.SystemRandom()
        if len(arm_names) == 2:
            # Exact stratified counterbalancing per body for single-order pairwise comparisons
            by_body: dict[str, list[str]] = {}
            for sid in case_ids:
                by_body.setdefault(body_by_id.get(sid, "unknown"), []).append(sid)
            key = {}
            flip_global = 0
            for body in sorted(by_body):
                sids = by_body[body]
                n = len(sids)
                n_first = n // 2 + (1 if (n % 2 == 1 and flip_global % 2 == 0) else 0)
                if n % 2 == 1:
                    flip_global += 1
                orders = [(arm_names[0], arm_names[1])] * n_first + [(arm_names[1], arm_names[0])] * (n - n_first)
                rng.shuffle(orders)
                for sid, ord_pair in zip(sids, orders):
                    key[sid] = dict(zip(letters, ord_pair))
        else:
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
