"""Cross-platform ByeMark Kaggle GPU Controller (Windows, Linux, Android Termux).

Capabilities:
1. Priority Kaggle Auth:
   - Priority 1: deploy/config/kaggle.json (project-local override)
   - Priority 2: Global Kaggle CLI (~/.kaggle/kaggle.json or KAGGLE_* env vars)
2. Headless Kaggle GPU Push + Cloudflare Quick Tunnel live URL retrieval.
3. Live Kaggle log streaming over WebSocket (wss://<tunnel>/ws/admin/agent).
4. Automatic Backup Sync (stores ONLY original, cleaned, and small thumb.jpg;
   NEVER saves intermediate frames or masks) + lightweight jobs_index.json sync.
5. On-demand Asset Hydration: when a user opens an archived /job/<id> URL,
   Kaggle requests original/cleaned from this terminal and streams them back in
   8 MB chunks.
6. Idle-based 30-minute auto-shutdown (reset by terminal WS pings and job activity)
   + instant remote GPU shutdown on Ctrl+C.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ws_client import SimpleWebSocket, WebSocketClosed

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB chunks (Cloudflare Free Tier safe)
PLACEHOLDERS = {"", "ISI_USERNAME_KAGGLE_KAMU", "ISI_API_KEY_KAGGLE_KAMU", "YOUR_USERNAME", "YOUR_KEY"}
TUNNEL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


# ---------------------------------------------------------------------------
# 1. Priority Kaggle Auth Resolver (never logs or echoes API keys!)
# ---------------------------------------------------------------------------

def resolve_kaggle_auth(repo_root: Path, override_user: str = "") -> tuple[str, str, dict[str, str]]:
    """Return (username, source_label, env_for_kaggle_cli)."""
    env = os.environ.copy()
    cfg_dir = repo_root / "deploy" / "config"
    local_json = cfg_dir / "kaggle.json"

    # Priority 1: deploy/config/kaggle.json
    if local_json.exists():
        try:
            data = json.loads(local_json.read_text(encoding="utf-8-sig"))
            u = str(data.get("username", "") or "").strip()
            k = str(data.get("key") or data.get("token") or "").strip()
            if u not in PLACEHOLDERS and k not in PLACEHOLDERS:
                env["KAGGLE_CONFIG_DIR"] = str(cfg_dir)
                env["KAGGLE_USERNAME"] = u
                if k.startswith("KGAT_"):
                    env["KAGGLE_API_TOKEN"] = k
                    env.pop("KAGGLE_KEY", None)
                else:
                    env["KAGGLE_KEY"] = k
                    env.pop("KAGGLE_API_TOKEN", None)
                final_user = override_user.strip() or u
                print(f"[kaggle-auth] Priority 1 active -> deploy/config/kaggle.json (account: {final_user})", flush=True)
                return final_user, "deploy/config/kaggle.json", env
            print("[kaggle-auth] deploy/config/kaggle.json is placeholder/incomplete -> falling back to Kaggle CLI.", flush=True)
        except Exception:
            print("[kaggle-auth] deploy/config/kaggle.json unreadable -> falling back to Kaggle CLI.", flush=True)

    # Priority 2: Global Kaggle CLI package
    env.pop("KAGGLE_CONFIG_DIR", None)
    user = override_user.strip()

    global_json = Path.home() / ".kaggle" / "kaggle.json"
    if not user and global_json.exists():
        try:
            gd = json.loads(global_json.read_text(encoding="utf-8-sig"))
            if gd.get("username"):
                user = str(gd["username"]).strip()
        except Exception:
            pass

    if not user and env.get("KAGGLE_USERNAME"):
        user = env["KAGGLE_USERNAME"].strip()

    if not user:
        res = subprocess.run(["kaggle", "config", "view"], env=env, capture_output=True, text=True)
        m = re.search(r"username:\s*([^\r\n\s]+)", res.stdout + "\n" + res.stderr)
        if m and m.group(1) not in ("", "None"):
            user = m.group(1).strip()

    if not user:
        res = subprocess.run(
            ["kaggle", "kernels", "list", "--mine", "--page-size", "1"],
            env=env,
            capture_output=True,
            text=True,
        )
        for line in res.stdout.splitlines():
            m = re.match(r"^([A-Za-z0-9_-]+)/[A-Za-z0-9_-]+\s+", line)
            if m:
                user = m.group(1)
                break

    if not user:
        raise RuntimeError(
            "No Kaggle credentials found. Add deploy/config/kaggle.json or authenticate Kaggle CLI (~/.kaggle/kaggle.json)."
        )

    print(f"[kaggle-auth] Priority 2 active -> Kaggle CLI package (account: {user})", flush=True)
    return user, "kaggle-cli-package", env


# ---------------------------------------------------------------------------
# 2. Secret-Free Code Bundler (excludes deploy/config/kaggle.json & backups/)
# ---------------------------------------------------------------------------

def build_code_bundle(repo_root: Path, dest_zip: Path) -> None:
    include_dirs = ("byemark", "server", "web", "scripts")
    include_files = ("requirements.txt", "pyproject.toml", "deploy/launch.py")
    deploy_subdirs = ("deploy/kaggle", "deploy/colab")

    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_file in include_files:
            fp = repo_root / rel_file
            if fp.exists():
                zf.write(fp, rel_file)

        for rel_dir in (*include_dirs, *deploy_subdirs):
            base = repo_root / rel_dir
            if not base.exists():
                continue
            for p in base.rglob("*"):
                if not p.is_file():
                    continue
                if "__pycache__" in p.parts or p.suffix == ".pyc":
                    continue
                if p.name.lower() == "kaggle.json":
                    continue
                zf.write(p, p.relative_to(repo_root).as_posix())


# ---------------------------------------------------------------------------
# 3. Local Backup Store (stores ONLY original, cleaned, thumb.jpg + index JSON)
# ---------------------------------------------------------------------------

class LocalBackupStore:
    def __init__(self, backup_root: Path) -> None:
        self.root = backup_root.resolve()
        self.jobs_dir = self.root / "jobs"
        self.index_path = self.root / "jobs_index.json"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def load_index(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self.index_path.exists():
                return []
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                return data if isinstance(data, list) else list(data.get("jobs", []))
            except Exception:
                return []

    def save_index(self, entries: list[dict[str, Any]]) -> None:
        with self._lock:
            entries_sorted = sorted(entries, key=lambda x: float(x.get("created_at", 0)), reverse=True)
            tmp = self.index_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(entries_sorted, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.index_path)

    def build_sync_payload(self) -> list[dict[str, Any]]:
        """Return lightweight JSON list with tiny base64 thumbnails for Kaggle sidebar."""
        entries = self.load_index()
        out: list[dict[str, Any]] = []
        for item in entries:
            rec = dict(item)
            jid = rec.get("job_id", "")
            thumb_file = self.jobs_dir / jid / "thumb.jpg"
            if thumb_file.exists():
                try:
                    rec["thumb_b64"] = base64.b64encode(thumb_file.read_bytes()).decode("ascii")
                except Exception:
                    rec["thumb_b64"] = ""
            out.append(rec)
        return out

    def find_asset_file(self, job_id: str, kind: str) -> Path | None:
        jdir = self.jobs_dir / job_id
        if not jdir.exists():
            return None
        prefix = "original_" if kind == "original" else "cleaned_"
        for p in jdir.iterdir():
            if p.is_file() and p.name.startswith(prefix):
                return p
        return None

    def backup_completed_job(self, base_url: str, record: dict[str, Any]) -> None:
        """Download ONLY original, cleaned, and thumb.jpg from Kaggle into local backup."""
        jid = str(record.get("job_id", "")).strip()
        if not jid:
            return
        jdir = self.jobs_dir / jid
        jdir.mkdir(parents=True, exist_ok=True)

        orig_name = Path(str(record.get("filename", f"{jid}.mp4"))).name
        clean_name = Path(str(record.get("cleaned_filename") or f"{Path(orig_name).stem}_clean{Path(orig_name).suffix}")).name

        has_orig = self._download_file(f"{base_url}/api/jobs/{jid}/file/input", jdir / f"original_{orig_name}")
        has_clean = self._download_file(f"{base_url}/api/jobs/{jid}/file/output", jdir / f"cleaned_{clean_name}")
        has_thumb = self._download_file(f"{base_url}/api/jobs/{jid}/file/thumb", jdir / "thumb.jpg")
        if not has_thumb and record.get("thumb_b64"):
            try:
                (jdir / "thumb.jpg").write_bytes(base64.b64decode(record["thumb_b64"]))
                has_thumb = True
            except Exception:
                pass

        # Save metadata without bloating jobs_index.json with inline base64
        clean_rec = {
            "job_id": jid,
            "filename": orig_name,
            "cleaned_filename": clean_name,
            "created_at": record.get("created_at", time.time()),
            "status": "done",
            "elapsed_sec": record.get("elapsed_sec", 0.0),
            "mask_coverage_pct": record.get("mask_coverage_pct", 0.0),
            "media": record.get("media"),
            "has_original": has_orig,
            "has_cleaned": has_clean,
        }

        entries = [e for e in self.load_index() if e.get("job_id") != jid]
        entries.insert(0, clean_rec)
        self.save_index(entries)
        print(
            f"[backup] Saved job {jid} -> {jdir} (original={has_orig}, cleaned={has_clean}, thumb={has_thumb})",
            flush=True,
        )

    @staticmethod
    def _download_file(url: str, dst: Path) -> bool:
        tmp = dst.with_suffix(dst.suffix + ".part")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ByeMark-Controller/0.2"})
            with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as fout:
                shutil.copyfileobj(resp, fout, length=1024 * 1024)
            tmp.replace(dst)
            return True
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            print(f"[backup] Skipped {url}: {exc}", flush=True)
            return False

    def hydrate_assets_to_server(
        self,
        base_url: str,
        token: str,
        job_id: str,
        kinds: list[str],
    ) -> bool:
        """Upload requested original/cleaned asset(s) from local backup to Kaggle in 8 MB chunks."""
        headers_base = {"X-Shutdown-Token": token, "User-Agent": "ByeMark-Controller/0.2"}
        all_ok = True

        for kind in kinds:
            asset = self.find_asset_file(job_id, kind)
            if asset is None or not asset.exists():
                print(f"[sync] Requested {kind} for job {job_id} not found in local backup.", flush=True)
                all_ok = False
                continue

            logical_name = asset.name
            for pfx in ("original_", "cleaned_"):
                if logical_name.startswith(pfx):
                    logical_name = logical_name[len(pfx) :]
                    break

            size = asset.stat().st_size
            total_chunks = max(1, (size + CHUNK_SIZE - 1) // CHUNK_SIZE)
            print(f"[sync] Uploading backup {kind} for job {job_id} ({size / (1024 * 1024):.2f} MB, {total_chunks} chunk(s))...", flush=True)

            try:
                # 1. Init
                init_body = json.dumps({"filename": logical_name, "total_chunks": total_chunks}).encode("utf-8")
                req_init = urllib.request.Request(
                    f"{base_url}/api/admin/hydrate/{job_id}/{kind}/init",
                    data=init_body,
                    headers={**headers_base, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_init, timeout=30):
                    pass

                # 2. Chunks
                with asset.open("rb") as fin:
                    for idx in range(total_chunks):
                        chunk = fin.read(CHUNK_SIZE)
                        req_ch = urllib.request.Request(
                            f"{base_url}/api/admin/hydrate/{job_id}/{kind}/chunk/{idx}",
                            data=chunk,
                            headers={**headers_base, "Content-Type": "application/octet-stream"},
                            method="PUT",
                        )
                        with urllib.request.urlopen(req_ch, timeout=120):
                            pass

                # 3. Complete
                req_comp = urllib.request.Request(
                    f"{base_url}/api/admin/hydrate/{job_id}/{kind}/complete",
                    data=b"{}",
                    headers={**headers_base, "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_comp, timeout=60):
                    pass
                print(f"[sync] Hydrated {kind} for job {job_id} successfully.", flush=True)
            except Exception as exc:
                print(f"[sync] Failed uploading {kind} for job {job_id}: {exc}", flush=True)
                all_ok = False

        return all_ok


# ---------------------------------------------------------------------------
# 4. Kaggle Push + Live WS Agent Session
# ---------------------------------------------------------------------------

def _run_kaggle(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(["kaggle", *args], env=env, capture_output=True, text=True)


def deploy_kaggle_server(
    repo_root: Path,
    kaggle_user: str,
    kaggle_env: dict[str, str],
    dataset_slug: str,
    kernel_slug: str,
    message: str,
    idle_minutes: int,
    no_relay: bool,
    wait_url_timeout: int,
) -> tuple[str, str]:
    """Push dataset + GPU kernel and return (live_url, shutdown_token)."""
    stage_dir = Path(tempfile.gettempdir()) / "byemark_kaggle_code_stage"
    kernel_dir = Path(tempfile.gettempdir()) / "byemark_kaggle_kernel_stage"
    for d in (stage_dir, kernel_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Secret-free code bundle
    zip_path = stage_dir / "byemark_bundle.zip"
    build_code_bundle(repo_root, zip_path)

    # 2. Ephemeral relay + shutdown/WS token
    notify_topic = ""
    notify_url = ""
    if not no_relay:
        notify_topic = f"byemark-qt-{uuid.uuid4().hex[:14]}"
        notify_url = f"https://ntfy.sh/{notify_topic}"

    shutdown_token = uuid.uuid4().hex
    runtime_cfg = {
        "mode": "serve",
        "idle_minutes": idle_minutes,
        "notify_url": notify_url,
        "shutdown_token": shutdown_token,
    }
    (stage_dir / "runtime_config.json").write_text(json.dumps(runtime_cfg, indent=2), encoding="utf-8")

    ds_meta = {
        "title": "ByeMark Code Bundle",
        "id": f"{kaggle_user}/{dataset_slug}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (stage_dir / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

    # 3. Sync private Kaggle dataset
    print(f"[kaggle-push] Syncing private dataset {kaggle_user}/{dataset_slug}...", flush=True)
    st = _run_kaggle(["datasets", "status", f"{kaggle_user}/{dataset_slug}"], kaggle_env)
    if st.returncode == 0:
        up = _run_kaggle(["datasets", "version", "-p", str(stage_dir), "-m", message], kaggle_env)
    else:
        up = _run_kaggle(["datasets", "create", "-p", str(stage_dir)], kaggle_env)
    if up.stdout.strip():
        print(up.stdout.strip(), flush=True)
    if up.returncode != 0:
        raise RuntimeError(f"Failed to sync Kaggle dataset:\n{up.stderr}")

    print("[kaggle-push] Waiting for Kaggle dataset to reach 'ready' state...", flush=True)
    for _ in range(24):
        ds_st = _run_kaggle(["datasets", "status", f"{kaggle_user}/{dataset_slug}"], kaggle_env)
        if ds_st.stdout.strip() == "ready":
            break
        time.sleep(5)

    # 4. Generate dynamic kernel-metadata.json for active account and push GPU kernel
    shutil.copy2(repo_root / "deploy" / "kaggle" / "kaggle_server.py", kernel_dir / "kaggle_server.py")
    k_meta = {
        "id": f"{kaggle_user}/{kernel_slug}",
        "title": "ByeMark Web Server",
        "code_file": "kaggle_server.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [f"{kaggle_user}/{dataset_slug}"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(k_meta, indent=2), encoding="utf-8")

    print(f"[kaggle-push] Pushing headless GPU kernel {kaggle_user}/{kernel_slug} (idle auto-shutdown: {idle_minutes}m)...", flush=True)
    push = _run_kaggle(["kernels", "push", "-p", str(kernel_dir)], kaggle_env)
    out_text = (push.stdout + "\n" + push.stderr).strip()
    if out_text:
        print(out_text, flush=True)
    if push.returncode != 0 or "Kernel push error" in out_text:
        raise RuntimeError(
            f"Kaggle rejected kernel push. Check active sessions at https://www.kaggle.com/code/{kaggle_user}/{kernel_slug}"
        )

    if no_relay:
        return "", shutdown_token

    # 5. Poll for live QuickTunnel URL
    print(f"[kaggle-push] Waiting for Kaggle GPU boot & Cloudflare Quick Tunnel URL (timeout {wait_url_timeout}s)...", flush=True)
    elapsed = 0
    live_url = ""
    while elapsed < wait_url_timeout:
        time.sleep(6)
        elapsed += 6
        ks = _run_kaggle(["kernels", "status", f"{kaggle_user}/{kernel_slug}"], kaggle_env)
        status_line = (ks.stdout or ks.stderr).strip()
        if "ERROR" in status_line or "CANCEL" in status_line:
            raise RuntimeError(f"Kaggle kernel stopped unexpectedly: {status_line}")

        try:
            with urllib.request.urlopen(f"https://ntfy.sh/{notify_topic}/json?poll=1&since=10m", timeout=8) as r:
                raw = r.read().decode("utf-8", errors="ignore")
                for ln in raw.splitlines():
                    if not ln.strip():
                        continue
                    obj = json.loads(ln)
                    msg = str(obj.get("message", ""))
                    m = TUNNEL_RE.search(msg)
                    if m:
                        live_url = m.group(0)
        except Exception:
            pass

        if live_url:
            break
        print(f"[kaggle-push] ({elapsed}s) {status_line}", flush=True)

    if not live_url:
        raise RuntimeError(f"Tunnel URL did not arrive within {wait_url_timeout}s.")
    return live_url, shutdown_token


def send_http_shutdown(base_url: str, token: str) -> bool:
    try:
        req = urllib.request.Request(
            f"{base_url}/api/admin/shutdown",
            data=b"{}",
            headers={"X-Shutdown-Token": token, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10):
            return True
    except Exception:
        return False


def run_ws_session(
    base_url: str,
    token: str,
    store: LocalBackupStore,
    idle_minutes: int,
) -> None:
    """Maintain live WebSocket connection for logs, ping, job backup, hydration, and Ctrl+C shutdown."""
    ws_url = base_url.replace("https://", "wss://").replace("http://", "ws://") + f"/ws/admin/agent?token={token}"
    stop_event = threading.Event()
    active_ws: list[SimpleWebSocket | None] = [None]

    def _on_signal(_signum, _frame) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    print(f"[agent] Connecting live WS stream (logs + backup sync + {idle_minutes}m idle ping)...", flush=True)
    print("[agent] Press Ctrl+C anytime to shut down Kaggle GPU immediately.", flush=True)

    try:
        while not stop_event.is_set():
            ws = SimpleWebSocket(ws_url, timeout=5.0)
            try:
                ws.connect()
                active_ws[0] = ws
                print("[agent] WebSocket connected! Syncing local job history index...", flush=True)

                # Sync lightweight JSON history + tiny thumbnails to Kaggle sidebar
                index_payload = store.build_sync_payload()
                ws.send_json({"type": "sync_index", "jobs": index_payload})
                last_ping = time.time()

                while not stop_event.is_set():
                    if time.time() - last_ping >= 25.0:
                        ws.send_json({"type": "ping"})
                        last_ping = time.time()

                    msg = ws.recv_json()
                    if msg is None:
                        continue

                    mtype = msg.get("type", "")
                    if mtype == "log":
                        print(f"[kaggle] {msg.get('line', '')}", flush=True)
                    elif mtype == "sync_ack":
                        print(f"[sync] Kaggle loaded {msg.get('imported', 0)} archived job(s) into sidebar.", flush=True)
                    elif mtype == "job_completed":
                        rec = msg.get("job") or {}
                        threading.Thread(
                            target=store.backup_completed_job,
                            args=(base_url, rec),
                            daemon=True,
                        ).start()
                    elif mtype == "fetch_asset":
                        req_id = str(msg.get("request_id", ""))
                        jid = str(msg.get("job_id", ""))
                        kinds = list(msg.get("kinds", ["cleaned", "original"]))

                        def _do_hydrate(r_id: str, j_id: str, k_list: list[str], sock: SimpleWebSocket) -> None:
                            ok = store.hydrate_assets_to_server(base_url, token, j_id, k_list)
                            try:
                                sock.send_json({"type": "fetch_done", "request_id": r_id, "ok": ok})
                            except Exception:
                                pass

                        threading.Thread(
                            target=_do_hydrate,
                            args=(req_id, jid, kinds, ws),
                            daemon=True,
                        ).start()
                    elif mtype == "shutdown_ack":
                        stop_event.set()
                        break

            except (WebSocketClosed, ConnectionError, OSError) as exc:
                if stop_event.is_set():
                    break
                print(f"[agent] WS disconnected ({exc}); reconnecting in 4s...", flush=True)
                time.sleep(4.0)
            finally:
                active_ws[0] = None
                ws.close()
    finally:
        print("\n[agent] Ctrl+C / disconnect -> sending immediate shutdown signal to Kaggle GPU...", flush=True)
        ws_ref = active_ws[0]
        if ws_ref is not None:
            try:
                ws_ref.send_json({"type": "shutdown"})
            except Exception:
                pass
            ws_ref.close()
        if send_http_shutdown(base_url, token):
            print("[agent] Shutdown signal delivered! Kaggle GPU is stopping now.", flush=True)
        else:
            print(f"[agent] Server already stopping (or will auto-stop after {idle_minutes}m idle).", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="ByeMark Cross-Platform Kaggle Controller (Windows / Linux / Termux)")
    parser.add_argument("--kaggle-user", default="", help="Optional override username")
    parser.add_argument("--dataset-slug", default="byemark-code")
    parser.add_argument("--kernel-slug", default="byemark-web-server")
    parser.add_argument("--message", default="Push ByeMark bundle from local")
    parser.add_argument("--idle-minutes", "--duration-minutes", dest="idle_minutes", type=int, default=30)
    parser.add_argument("--backup-dir", default=str(REPO_ROOT / "backups"), help="Local backup directory for jobs_index.json and media")
    parser.add_argument("--detach", action="store_true", help="Exit after URL prints (no live WS stream or backup sync)")
    parser.add_argument("--no-relay", action="store_true", help="Skip ntfy.sh URL relay")
    parser.add_argument("--wait-url-timeout", type=int, default=240)
    args = parser.parse_args()

    kaggle_user, source_label, kaggle_env = resolve_kaggle_auth(REPO_ROOT, args.kaggle_user)
    store = LocalBackupStore(Path(args.backup_dir))

    live_url, shutdown_token = deploy_kaggle_server(
        repo_root=REPO_ROOT,
        kaggle_user=kaggle_user,
        kaggle_env=kaggle_env,
        dataset_slug=args.dataset_slug,
        kernel_slug=args.kernel_slug,
        message=args.message,
        idle_minutes=args.idle_minutes,
        no_relay=args.no_relay,
        wait_url_timeout=args.wait_url_timeout,
    )

    if not live_url:
        print(f"[kaggle-push] Kernel pushed! Idle auto-shutdown armed for {args.idle_minutes}m.", flush=True)
        return 0

    print("\n" + "=" * 64, flush=True)
    print(f"BYEMARK LIVE WEB CONVERTER: {live_url}", flush=True)
    print(f"Account: {kaggle_user} ({source_label}) | Idle auto-shutdown: {args.idle_minutes}m", flush=True)
    print(f"Local backup dir: {store.root}", flush=True)
    print("=" * 64 + "\n", flush=True)

    if args.detach:
        print(f"[kaggle-push] Detached mode: Kaggle GPU will auto-shutdown after {args.idle_minutes}m idle.", flush=True)
        return 0

    run_ws_session(live_url, shutdown_token, store, args.idle_minutes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
