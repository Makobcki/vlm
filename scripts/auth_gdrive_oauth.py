#!/usr/bin/env python3
"""One-time Google Drive OAuth2 refresh-token helper and optional Drive #2 seed uploader."""

from __future__ import annotations

import argparse
import gzip
import http.server
import os
import shutil
import socket
import sqlite3
import sys
import tempfile
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

import requests

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fp8_pipeline.config import load_config  # noqa: E402
from fp8_pipeline.state import PipelineStateDB  # noqa: E402
from fp8_pipeline.uploader import GDRIVE_SCOPES, create_uploader  # noqa: E402

_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
_DRIVE_ABOUT_ENDPOINT = "https://www.googleapis.com/drive/v3/about"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_loopback_auth(client_id: str, port: int, open_browser: bool) -> tuple[str, str]:
    """Open Google OAuth consent screen and capture the authorization code on loopback."""
    redirect_uri = f"http://127.0.0.1:{port}"
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(GDRIVE_SCOPES),
        "access_type": "offline",
        "prompt": "consent",
    }
    auth_url = f"{_AUTH_ENDPOINT}?{urllib.parse.urlencode(params)}"
    captured: dict[str, str | None] = {"code": None, "error": None}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "code" in qs:
                captured["code"] = qs["code"][0]
                body = b"<h1>Authorization complete. You can close this tab.</h1>"
            else:
                captured["error"] = qs.get("error", ["missing_code"])[0]
                body = f"<h1>Authorization failed: {captured['error']}</h1>".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.HTTPServer(("127.0.0.1", port), _Handler)
    print(
        "\nOpen this URL in your browser and sign in with the target Google Drive account:\n\n"
        f"{auth_url}\n"
    )
    if open_browser:
        webbrowser.open(auth_url)
    try:
        while captured["code"] is None and captured["error"] is None:
            server.handle_request()
    finally:
        server.server_close()

    if captured["error"] or not captured["code"]:
        raise RuntimeError(f"OAuth authorization failed: {captured['error']}")
    return str(captured["code"]), redirect_uri


def _exchange_code(
    *,
    client_id: str,
    client_secret: str,
    code: str,
    redirect_uri: str,
) -> dict[str, Any]:
    resp = requests.post(
        _TOKEN_ENDPOINT,
        data={
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
        timeout=30.0,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Token exchange failed (HTTP {resp.status_code}): {resp.text[:500]}")
    payload = resp.json()
    if not payload.get("refresh_token"):
        raise RuntimeError(
            "Google did not return a refresh_token. Ensure prompt=consent and access_type=offline."
        )
    return dict(payload)


def _check_drive_account(access_token: str) -> dict[str, Any]:
    resp = requests.get(
        _DRIVE_ABOUT_ENDPOINT,
        params={"fields": "user(emailAddress,displayName),storageQuota"},
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=30.0,
    )
    resp.raise_for_status()
    return dict(resp.json())


def _seed_drive_from_local_state(
    *,
    config_path: Path,
    seed_dir: Path,
    reset_daily_uploads: bool,
) -> None:
    """Upload `dino_pca.pt`, `state.db.gz`, and global Danbooru stats onto the target Drive."""
    cfg = load_config(config_path)
    uploader = create_uploader(cfg, dry_run=False, local_only=False)
    try:
        pca_src = seed_dir / cfg.pca_path.name
        if not pca_src.is_file():
            raise FileNotFoundError(f"Missing required {pca_src}")
        uploader.upload_file(pca_src, uploader.remote_pca_path())
        print(f"Uploaded {pca_src} -> {uploader.remote_pca_path()}")

        stats_src = seed_dir / "danbooru_index_base_global_stats.json"
        if stats_src.is_file():
            uploader.push_state_artifact(
                stats_src,
                "danbooru_index_base_global_stats.json.gz",
                gzip_compress=True,
            )
            print(f"Uploaded {stats_src} -> state/danbooru_index_base_global_stats.json.gz")

        db_src = seed_dir / "state.db"
        gz_src = seed_dir / "state.db.gz"
        if not db_src.is_file() and not gz_src.is_file():
            raise FileNotFoundError(f"Missing state.db or state.db.gz in {seed_dir}")

        with tempfile.TemporaryDirectory(prefix=".seed_drive_", dir=str(seed_dir)) as td:
            seed_db_copy = Path(td) / "state_seed.db"
            if db_src.is_file():
                with PipelineStateDB(db_src) as orig_db:
                    orig_db.create_snapshot(seed_db_copy)
            else:
                with gzip.open(gz_src, "rb") as src_fh, seed_db_copy.open("wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)

            if reset_daily_uploads:
                conn = sqlite3.connect(str(seed_db_copy))
                try:
                    with conn:
                        conn.execute("DELETE FROM daily_uploads")
                finally:
                    conn.close()
                print("Cleared daily_uploads on Drive #2 seed copy (fresh 750 GB/day budget).")

            with PipelineStateDB(seed_db_copy) as seed_db:
                uploader.push_remote_state(seed_db)
            print("Atomically pushed seed state/state.db.gz to target Google Drive.")
    finally:
        if hasattr(uploader, "close"):
            uploader.close()


def main() -> int:
    """Authorize a Google OAuth client for headless Drive uploads and optionally seed Drive #2."""
    parser = argparse.ArgumentParser(
        description="Obtain GDRIVE_OAUTH_REFRESH_TOKEN for headless Kaggle/Modal Drive uploads."
    )
    parser.add_argument(
        "--client-id",
        default=os.environ.get("GDRIVE_OAUTH_CLIENT_ID", ""),
        help="Google OAuth Client ID (or set GDRIVE_OAUTH_CLIENT_ID).",
    )
    parser.add_argument(
        "--client-secret",
        default=os.environ.get("GDRIVE_OAUTH_CLIENT_SECRET", ""),
        help="Google OAuth Client Secret (or set GDRIVE_OAUTH_CLIENT_SECRET).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Local loopback callback port (default: auto-selected free port).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Print the OAuth URL without automatically launching a browser.",
    )
    parser.add_argument(
        "--manual-code",
        default=None,
        help="Exchange an already-copied authorization code instead of starting loopback server.",
    )
    parser.add_argument(
        "--redirect-uri",
        default="http://127.0.0.1",
        help="Redirect URI used with --manual-code.",
    )
    parser.add_argument(
        "--seed-from-dir",
        type=Path,
        default=None,
        help=(
            "Optional local directory containing dino_pca.pt and state.db(.gz) to seed onto the "
            "newly authorized Google Drive."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config_kaggle_tpu_v5e8_10m.yaml"),
        help="Pipeline config YAML used with --seed-from-dir.",
    )
    parser.add_argument(
        "--keep-daily-uploads",
        action="store_true",
        help="Preserve daily_uploads table when seeding (default: reset for a fresh 2nd account).",
    )
    args = parser.parse_args()

    client_id = str(args.client_id).strip()
    client_secret = str(args.client_secret).strip()
    if not client_id or not client_secret:
        parser.error("Provide --client-id and --client-secret (or GDRIVE_OAUTH_CLIENT_ID/SECRET).")

    if args.manual_code:
        code = str(args.manual_code).strip()
        redirect_uri = str(args.redirect_uri).strip()
    else:
        port = int(args.port) if int(args.port) > 0 else _find_free_port()
        code, redirect_uri = _run_loopback_auth(
            client_id=client_id,
            port=port,
            open_browser=not args.no_browser,
        )

    tokens = _exchange_code(
        client_id=client_id,
        client_secret=client_secret,
        code=code,
        redirect_uri=redirect_uri,
    )
    about = _check_drive_account(str(tokens["access_token"]))
    user = about.get("user") or {}
    quota = about.get("storageQuota") or {}
    limit_gb = int(quota.get("limit", 0)) / (1024**3) if quota.get("limit") else 0.0
    usage_gb = int(quota.get("usage", 0)) / (1024**3) if quota.get("usage") else 0.0
    print(
        f"Authenticated Google Drive account: {user.get('emailAddress', 'unknown')} "
        f"(storage: {usage_gb:.1f} / {limit_gb:.1f} GB)"
    )
    print("\nAdd these secrets to Kaggle Secrets (or local .env — never commit to git):")
    print(f"GDRIVE_OAUTH_CLIENT_ID={client_id}")
    print(f"GDRIVE_OAUTH_CLIENT_SECRET={client_secret}")
    print(f"GDRIVE_OAUTH_REFRESH_TOKEN={tokens['refresh_token']}")

    if args.seed_from_dir is not None:
        os.environ["GDRIVE_OAUTH_CLIENT_ID"] = client_id
        os.environ["GDRIVE_OAUTH_CLIENT_SECRET"] = client_secret
        os.environ["GDRIVE_OAUTH_REFRESH_TOKEN"] = str(tokens["refresh_token"])
        _seed_drive_from_local_state(
            config_path=args.config,
            seed_dir=args.seed_from_dir,
            reset_daily_uploads=not args.keep_daily_uploads,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
