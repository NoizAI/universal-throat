#!/usr/bin/env python3
"""Sanctioned AWS Spot GPU lease manager for Universal Throat Route A experiments.

Uses the team's `noiz-gpu-api` web-launch endpoint via `/mnt/noiz-code/pengjun/aws-eval-core/v1/runtime/spot.py`.
All lease state lives outside git at `/var/tmp/ut-phys-spot/`. Never logs auth tokens or secrets.

Subcommands:
  acquire   Acquire 1 Spot GPU+CPU node (prefers g6.8xlarge -> g5.8xlarge -> g6e.8xlarge -> g6.4xlarge -> g5.4xlarge)
  status    Show active lease EC2 state, SSH reachability, GPU util/mem, CPU load, uptime
  release   Exact-identity release (API release + EC2 terminate fallback + Spot request settle)
  guard     Idle/TTL watchdog daemon (auto-releases if age > 8h or idle 45m continuously)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

sys.path.insert(0, "/mnt/noiz-code/pengjun/aws-eval-core/v1/runtime")
import spot  # noqa: E402

BASE = spot.API.removesuffix("web-launch/")
PREFIX = "pengjun-utphys-"
STATE_ROOT = Path("/var/tmp/ut-phys-spot")
LEASES_DIR = STATE_ROOT / "leases"
ACTIVE_PATH = STATE_ROOT / "active_lease.json"
HEARTBEAT_PATH = STATE_ROOT / "guard_heartbeat.json"

SSH_KEY = Path("/root/.ssh/intern_superpod_ed25519")
SSH_PUB = Path("/root/.ssh/intern_superpod_ed25519.pub")

PREFERENCE: list[str] = [
    "g6.8xlarge-us-east-2c",
    "g6.8xlarge-us-east-2b",
    "g6.8xlarge-us-east-2a",
    "g5.8xlarge-us-east-2b",
    "g5.8xlarge-us-east-2c",
    "g5.8xlarge-us-east-2a",
    "g6e.8xlarge-us-east-2c",
    "g6e.8xlarge-us-east-2b",
    "g6e.8xlarge-us-east-2a",
    "g6.4xlarge-us-east-2c",
    "g6.4xlarge-us-east-2b",
    "g6.4xlarge-us-east-2a",
    "g5.4xlarge-us-east-2b",
    "g5.4xlarge-us-east-2c",
    "g5.4xlarge-us-east-2a",
]
ALLOWED_TYPES = {p.split("-us-")[0] for p in PREFERENCE}
ALLOWED_REGIONS = ("us-east-2",)
CLOSED = {"failed", "expired", "cancelled", "canceled", "released"}
CAPACITY_ERRORS = {
    "InsufficientInstanceCapacity",
    "InsufficientSpotInstanceCapacity",
    "MaxSpotInstanceCountExceeded",
    "VcpuLimitExceeded",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        tmp = f.name
        json.dump(data, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def api(method: str, path: str, **kw: Any) -> requests.Response:
    for attempt in range(5):
        r = requests.request(
            method, BASE + path, headers=spot.auth(), timeout=25, allow_redirects=False, **kw
        )
        if 200 <= r.status_code < 300:
            return r
        if method == "GET" and r.status_code == 429 and attempt < 4:
            time.sleep(min(30, 3 * (attempt + 1)))
            continue
        raise requests.HTTPError(f"web-launch HTTP {r.status_code}: {r.text[:200]}", response=r)


def api_get(path: str) -> Any:
    return api("GET", path).json()


def ec2(region: str, command: str, *args: str) -> dict[str, Any]:
    if region not in ALLOWED_REGIONS:
        raise ValueError(f"region not allowed: {region}")
    allowed = {
        "describe-instances",
        "describe-spot-instance-requests",
        "terminate-instances",
        "cancel-spot-instance-requests",
    }
    if command not in allowed:
        raise ValueError(f"unauthorized EC2 command: {command}")
    out = subprocess.check_output(
        ["aws", "ec2", command, "--region", region, *args, "--output", "json"], timeout=45
    )
    return json.loads(out)


def verify_owned(st: dict[str, Any], d: dict[str, Any]) -> None:
    tags = {x["Key"]: x["Value"] for x in d.get("Tags", [])}
    if not (
        st["name"] == PREFIX + st["operation_id"]
        and st["purchase"] == "spot"
        and st["instance_type"] in ALLOWED_TYPES
        and d["InstanceId"] == st["instance_id"]
        and d["InstanceType"] == st["instance_type"]
        and tags.get("Name") == st["name"]
        and d.get("InstanceLifecycle") == "spot"
    ):
        raise ValueError("EC2 ownership or market mismatch")


def describe_instance(st: dict[str, Any]) -> dict[str, Any]:
    rs = ec2(st["region"], "describe-instances", "--instance-ids", st["instance_id"])
    rows = [row for r in rs["Reservations"] for row in r["Instances"]]
    if len(rows) != 1:
        raise RuntimeError(f"expected 1 instance for {st['instance_id']}, got {len(rows)}")
    verify_owned(st, rows[0])
    return rows[0]


def snapshot(st: dict[str, Any], row: dict[str, Any], folder: Path) -> None:
    if (row["machine_name"], row["profile"], row["region"], row["purchase"]) != (
        st["name"],
        st["profile"],
        st["region"],
        "spot",
    ):
        raise ValueError("request metadata mismatch")
    for field, values in [
        ("request_id", [row["id"]]),
        ("machine_id", row.get("machine_ids")),
        ("instance_id", row.get("instance_ids")),
    ]:
        if values:
            (value,) = values
            if st.get(field, value) != value:
                raise ValueError(f"identity changed for {field}")
            st[field] = value
    st["state"] = row["state"]
    save_json(folder / "aws_instance.json", st)


def settle_spot(st: dict[str, Any], sir: str | None) -> str | None:
    if not sir:
        return None
    if not sir.startswith("sir-"):
        raise ValueError(f"invalid spot request id: {sir}")
    while True:
        rows = ec2(st["region"], "describe-spot-instance-requests", "--spot-instance-request-ids", sir)[
            "SpotInstanceRequests"
        ]
        (row,) = rows
        if row["SpotInstanceRequestId"] != sir or row.get("InstanceId") != st["instance_id"]:
            raise ValueError("Spot identity mismatch")
        state = row["State"]
        if state in ("closed", "cancelled", "failed"):
            return state
        if state in ("open", "active", "disabled") and row.get("Type") == "persistent":
            ec2(st["region"], "cancel-spot-instance-requests", "--spot-instance-request-ids", sir)
        time.sleep(3)


def release_lease(st: dict[str, Any], folder: Path) -> dict[str, Any]:
    if st["name"] != PREFIX + st["operation_id"]:
        raise ValueError("unowned lease prefix")
    if (
        (st.get("not_submitted") or st.get("rejected_http") in (400, 401, 403, 404, 422, 429))
        and not st.get("request_id")
        and not st.get("instance_id")
    ):
        receipt = dict(st, final_state="no_instance", verified_at=now())
        save_json(folder / "release_confirmed.json", receipt)
        return receipt

    while not st.get("instance_id"):
        if not st.get("request_id"):
            # Reconcile by name
            reqs = api_get("web-launch/requests")["requests"]
            matches = [
                r
                for r in reqs
                if r.get("machine_name") == st["name"] or r.get("operation_id") == st["operation_id"]
            ]
            if not matches:
                insts = ec2(st["region"], "describe-instances", "--filters", f"Name=tag:Name,Values={st['name']}")
                n_inst = sum(len(g["Instances"]) for g in insts["Reservations"])
                if n_inst == 0:
                    receipt = dict(st, final_state="no_instance", verified_at=now())
                    save_json(folder / "release_confirmed.json", receipt)
                    return receipt
                raise RuntimeError(f"untracked EC2 instance for {st['name']}")
            (row,) = matches
        else:
            row = api_get("web-launch/requests/" + st["request_id"])
        snapshot(st, row, folder)
        if st.get("instance_id"):
            break
        if row["state"] in CLOSED:
            if row.get("may_be_billing") or row.get("creation_outcome_unknown") or row.get("machine_ids"):
                raise RuntimeError("uncertain billing state on closed request")
            receipt = dict(st, final_state="no_instance", verified_at=now())
            save_json(folder / "release_confirmed.json", receipt)
            return receipt
        if row["state"] not in ("cancelling", "canceling"):
            try:
                api("POST", "web-launch/requests/" + st["request_id"] + "/cancel")
            except requests.HTTPError:
                pass
        time.sleep(3)

    d = describe_instance(st)
    sir = d.get("SpotInstanceRequestId")
    mid = st.get("machine_id")
    status: Any = None
    if d["State"]["Name"] not in ("shutting-down", "terminated") and mid:
        try:
            machine = api_get("machines/" + mid)
            if machine["provider_instance_id"] != st["instance_id"] or machine["name"] != st["name"]:
                raise ValueError("machine ownership changed")
            ownership = machine["ownership"]
            version = ownership.get("version", ownership.get("ownership_version"))
            if version is None:
                raise RuntimeError("missing ownership version")
            body = dict(
                instance_id=st["instance_id"],
                confirm_name=st["name"],
                ownership_version=version,
            )
            status = api("POST", "machines/" + mid + "/release", json=body).status_code
        except requests.RequestException as exc:
            status = getattr(exc.response, "status_code", type(exc).__name__)

    fallback = False
    start = time.monotonic()
    while True:
        d = describe_instance(st)
        state = d["State"]["Name"]
        if state == "terminated":
            break
        if state != "shutting-down" and (status not in (200, 202, 204) or time.monotonic() - start > 90) and not fallback:
            ec2(st["region"], "terminate-instances", "--instance-ids", st["instance_id"])
            fallback = True
        time.sleep(4)

    spot_state = settle_spot(st, sir)
    receipt = dict(
        st,
        api_release_http=status,
        ec2_terminate_fallback=fallback,
        final_state=state,
        spot_request_id=sir,
        spot_request_state=spot_state,
        verified_at=now(),
    )
    save_json(folder / "release_confirmed.json", receipt)
    return receipt


def ssh_cmd(user: str, ip: str, remote_cmd: str, timeout: int = 20) -> subprocess.CompletedProcess[str]:
    cmd = [
        "ssh",
        "-i", str(SSH_KEY),
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=7",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR",
        f"{user}@{ip}",
        remote_cmd,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def cmd_acquire(args: argparse.Namespace) -> None:
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    if ACTIVE_PATH.exists():
        existing = read_json(ACTIVE_PATH)
        if not args.force:
            print(json.dumps({"error": "active_lease_exists", "lease": existing}, indent=2))
            raise SystemExit(1)

    pubkey = SSH_PUB.read_text().strip()
    profiles = {p["name"]: p for p in api_get("web-launch/profiles")}
    candidates = [
        profiles[name]
        for name in PREFERENCE
        if name in profiles
        and profiles[name].get("region") in ALLOWED_REGIONS
        and "spot" in profiles[name].get("purchase_options", [])
    ]
    if args.profile:
        candidates = [profiles[args.profile]]
    if not candidates:
        raise RuntimeError("no matching Spot GPU profiles available")

    print(f"[{now()}] Trying {len(candidates)} Spot GPU profiles in order...", flush=True)
    for prof in candidates:
        op = str(uuid.uuid4())
        folder = LEASES_DIR / op
        payload = {
            "operation_id": op,
            "profile": prof["name"],
            "count": 1,
            "purchase": "spot",
            "purpose": "Universal Throat pure-physics optimization (Route A)",
            "machine_name": PREFIX + op,
            "ssh_public_keys": [pubkey],
        }
        st: dict[str, Any] = {
            "operation_id": op,
            "profile": prof["name"],
            "region": prof["region"],
            "instance_type": prof["instance_type"],
            "gpu_models": prof.get("gpu_models"),
            "vcpus": prof.get("vcpus"),
            "purchase": "spot",
            "name": payload["machine_name"],
            "started_at": now(),
        }
        save_json(folder / "payload.json", payload)
        save_json(folder / "aws_instance.json", st)
        print(f"[{now()}] Submitting {prof['name']} (op={op[:8]})...", flush=True)
        created = False
        try:
            resp = api("POST", "web-launch/requests", json=payload)
            obj = resp.json()
            obj = obj.get("request", obj)
            st["request_id"] = obj["id"]
            created = True
            save_json(folder / "aws_instance.json", st)
            print(f"[{now()}] Request {st['request_id']} submitted (HTTP {resp.status_code})", flush=True)
        except requests.HTTPError as exc:
            code = exc.response.status_code
            st["rejected_http"] = code
            save_json(folder / "aws_instance.json", st)
            print(f"[{now()}] Rejected HTTP {code} for {prof['name']}: {exc}", flush=True)
            if code in (401, 403):
                raise
            time.sleep(3)
            continue

        # Poll until running + SSH ready, or failure/capacity error
        t0 = time.monotonic()
        failed_capacity = False
        while True:
            if time.monotonic() - t0 > 360:
                print(f"[{now()}] Timeout waiting for {prof['name']} — releasing", flush=True)
                release_lease(st, folder)
                break
            row = api_get("web-launch/requests/" + st["request_id"])
            snapshot(st, row, folder)
            state = row["state"]
            if state in CLOSED:
                err = row.get("error_code")
                print(f"[{now()}] {prof['name']} closed: state={state} err={err}", flush=True)
                if err in CAPACITY_ERRORS and not st.get("instance_id") and not row.get("may_be_billing"):
                    failed_capacity = True
                else:
                    release_lease(st, folder)
                break
            if st.get("machine_id") and st.get("instance_id"):
                machine = api_get("machines/" + st["machine_id"])
                inst = describe_instance(st)
                if inst["State"]["Name"] == "running" and machine.get("ip_address"):
                    ip = machine["ip_address"]
                    user = machine.get("ssh_user") or "ubuntu"
                    if ip not in (inst.get("PrivateIpAddress"), inst.get("PublicIpAddress")):
                        raise RuntimeError("IP mismatch between web-launch and EC2")
                    st["ip_address"] = ip
                    st["private_ip"] = inst.get("PrivateIpAddress")
                    st["public_ip"] = inst.get("PublicIpAddress")
                    st["ssh_user"] = user
                    st["az"] = inst.get("Placement", {}).get("AvailabilityZone")
                    save_json(folder / "aws_instance.json", st)

                    # Verify SSH + GPU + CPU
                    ssh_t0 = time.monotonic()
                    ready = False
                    while time.monotonic() - ssh_t0 < 240:
                        try:
                            p = ssh_cmd(
                                user,
                                ip,
                                "id -un && nproc && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
                                timeout=15,
                            )
                            if p.returncode == 0:
                                lines = [ln.strip() for ln in p.stdout.strip().splitlines() if ln.strip()]
                                st["verified_user"] = lines[0] if len(lines) > 0 else user
                                st["verified_nproc"] = int(lines[1]) if len(lines) > 1 else st.get("vcpus")
                                st["verified_gpu"] = lines[2] if len(lines) > 2 else ""
                                st["ready_at"] = now()
                                save_json(folder / "aws_instance.json", st)
                                save_json(ACTIVE_PATH, st)
                                ready = True
                                break
                        except subprocess.TimeoutExpired:
                            pass
                        if describe_instance(st)["State"]["Name"] != "running":
                            break
                        time.sleep(5)
                    if ready:
                        print(json.dumps({"status": "READY", "lease": st}, indent=2), flush=True)
                        return
                    print(f"[{now()}] SSH/GPU verification failed on {st['instance_id']} — releasing", flush=True)
                    release_lease(st, folder)
                    break
            time.sleep(5)

        if created and failed_capacity:
            time.sleep(2)
            continue

    raise RuntimeError("All preferred Spot GPU profiles failed capacity or startup")


def cmd_release(args: argparse.Namespace) -> None:
    if not ACTIVE_PATH.exists():
        print(json.dumps({"status": "no_active_lease"}))
        return
    st = read_json(ACTIVE_PATH)
    folder = LEASES_DIR / st["operation_id"]
    receipt = release_lease(st, folder)
    ACTIVE_PATH.unlink(missing_ok=True)
    print(json.dumps({"status": "RELEASED", "receipt": receipt}, indent=2), flush=True)


def _probe_remote(st: dict[str, Any]) -> dict[str, Any]:
    inst = describe_instance(st)
    ec2_state = inst["State"]["Name"]
    out: dict[str, Any] = {
        "instance_id": st["instance_id"],
        "instance_type": st["instance_type"],
        "profile": st["profile"],
        "ip": st["ip_address"],
        "ec2_state": ec2_state,
        "started_at": st["started_at"],
    }
    if ec2_state != "running":
        out["ssh_ok"] = False
        return out
    try:
        p = ssh_cmd(
            st["ssh_user"],
            st["ip_address"],
            "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits && cat /proc/loadavg",
            timeout=15,
        )
        if p.returncode == 0:
            lines = [ln.strip() for ln in p.stdout.strip().splitlines() if ln.strip()]
            gpu_parts = [x.strip() for x in lines[0].split(",")]
            load1 = float(lines[1].split()[0])
            out.update({
                "ssh_ok": True,
                "gpu_util_pct": float(gpu_parts[0]),
                "gpu_mem_used_mb": float(gpu_parts[1]),
                "gpu_mem_total_mb": float(gpu_parts[2]),
                "load1": load1,
            })
        else:
            out["ssh_ok"] = False
            out["ssh_err"] = p.stderr.strip()[:200]
    except subprocess.TimeoutExpired:
        out["ssh_ok"] = False
        out["ssh_err"] = "timeout"
    return out


def cmd_status(args: argparse.Namespace) -> None:
    if not ACTIVE_PATH.exists():
        print(json.dumps({"status": "no_active_lease"}))
        return
    st = read_json(ACTIVE_PATH)
    print(json.dumps(_probe_remote(st), indent=2))


def cmd_guard(args: argparse.Namespace) -> None:
    max_age_s = args.max_hours * 3600.0
    max_idle_s = args.max_idle_min * 60.0
    idle_since: float | None = None
    print(
        f"[{now()}] Guard active: max_hours={args.max_hours}, max_idle_min={args.max_idle_min}, poll={args.poll_s}s",
        flush=True,
    )
    while ACTIVE_PATH.exists():
        st = read_json(ACTIVE_PATH)
        age_s = (datetime.now(timezone.utc) - datetime.fromisoformat(st["started_at"])).total_seconds()
        reason: str | None = None
        info: dict[str, Any] = {}
        try:
            info = _probe_remote(st)
            if info["ec2_state"] in ("terminated", "shutting-down"):
                print(f"[{now()}] Instance already {info['ec2_state']}; guard exiting.", flush=True)
                ACTIVE_PATH.unlink(missing_ok=True)
                return
            if info.get("ssh_ok") and info.get("gpu_util_pct", 100) < 5.0 and info.get("load1", 10.0) < 1.0:
                if idle_since is None:
                    idle_since = time.monotonic()
            else:
                idle_since = None
        except Exception as exc:
            info = {"error": f"{type(exc).__name__}: {exc}"}

        idle_s = (time.monotonic() - idle_since) if idle_since is not None else 0.0
        hb = {
            "ts": now(),
            "age_s": round(age_s, 1),
            "idle_s": round(idle_s, 1),
            "max_age_s": max_age_s,
            "max_idle_s": max_idle_s,
            "probe": info,
        }
        save_json(HEARTBEAT_PATH, hb)

        if age_s >= max_age_s:
            reason = f"ttl_exceeded ({age_s/3600:.2f}h >= {args.max_hours}h)"
        elif idle_s >= max_idle_s:
            reason = f"idle_exceeded ({idle_s/60:.1f}m >= {args.max_idle_min}m)"

        if reason:
            print(f"[{now()}] AUTO-RELEASE triggered: {reason}", flush=True)
            folder = LEASES_DIR / st["operation_id"]
            receipt = release_lease(st, folder)
            ACTIVE_PATH.unlink(missing_ok=True)
            save_json(HEARTBEAT_PATH, {**hb, "released": True, "reason": reason, "receipt": receipt})
            return
        time.sleep(args.poll_s)
    print(f"[{now()}] No active lease; guard exiting.", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("acquire")
    pa.add_argument("--profile", default=None)
    pa.add_argument("--force", action="store_true")
    sub.add_parser("status")
    sub.add_parser("release")
    pg = sub.add_parser("guard")
    pg.add_argument("--max-hours", type=float, default=8.0)
    pg.add_argument("--max-idle-min", type=float, default=45.0)
    pg.add_argument("--poll-s", type=int, default=60)
    args = p.parse_args()
    {"acquire": cmd_acquire, "status": cmd_status, "release": cmd_release, "guard": cmd_guard}[args.cmd](args)


if __name__ == "__main__":
    main()
