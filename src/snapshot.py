"""Fetch and cache daily pre-deadline snapshots from the official FPL API."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"

# Clear User-Agent and polite delay between API requests.
USER_AGENT = "fpl-points-predictor/0.1 (time-aware-ml-research; polite-client)"
REQUEST_DELAY_SECONDS = 1.5
REQUEST_TIMEOUT_SECONDS = 20

# Only retain pre-deadline player fields specified for snapshots (plus IDs to join).
PLAYER_FIELDS = (
    "id",
    "web_name",
    "team",
    "element_type",
    "news",
    "news_added",
    "chance_of_playing_next_round",
    "now_cost",
    "selected_by_percent",
    "status",
    "form",
)


def fetch_json(session: requests.Session, url: str) -> Any:
    """Fetch JSON from a URL with explicit timeout and status checks."""
    response = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()


def extract_player_snapshot(bootstrap_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Filter bootstrap-static elements to the configured pre-deadline fields."""
    elements = bootstrap_data.get("elements")
    if not isinstance(elements, list):
        raise ValueError("bootstrap-static response missing 'elements' list")

    return [
        {field: player.get(field) for field in PLAYER_FIELDS}
        for player in elements
    ]


def find_todays_snapshot(snapshots_dir: Path, today_prefix: str) -> Path | None:
    """Return an existing snapshot folder for today's UTC date, if any."""
    if not snapshots_dir.exists():
        return None
    matches = sorted(
        p for p in snapshots_dir.iterdir()
        if p.is_dir() and p.name.startswith(today_prefix)
    )
    return matches[-1] if matches else None


def save_snapshot(
    snapshots_dir: Path,
    force: bool = False,
    delay_seconds: float = REQUEST_DELAY_SECONDS,
) -> Path:
    """Fetch FPL bootstrap-static and fixtures data into a timestamped folder."""
    now_utc = datetime.now(timezone.utc)
    today_prefix = now_utc.strftime("%Y-%m-%d")

    # Safe daily cache: avoid re-hitting the API if today's snapshot already exists.
    if not force:
        existing = find_todays_snapshot(snapshots_dir, today_prefix)
        if existing is not None:
            print(f"Using cached daily snapshot: {existing}")
            return existing

    snapshots_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = now_utc.strftime("%Y-%m-%d_%H-%M-%S")
    tmp_dir = snapshots_dir / f".tmp_{run_stamp}"
    target_dir = snapshots_dir / run_stamp

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    try:
        bootstrap_data = fetch_json(session, BOOTSTRAP_URL)
        time.sleep(delay_seconds)
        fixtures_data = fetch_json(session, FIXTURES_URL)

        players_snapshot = extract_player_snapshot(bootstrap_data)
        metadata = {
            "fetched_at_utc": now_utc.isoformat(),
            "bootstrap_url": BOOTSTRAP_URL,
            "fixtures_url": FIXTURES_URL,
            "player_count": len(players_snapshot),
            "fixture_count": len(fixtures_data) if isinstance(fixtures_data, list) else 0,
            "player_fields": list(PLAYER_FIELDS),
        }

        tmp_dir.mkdir(parents=True, exist_ok=True)
        (tmp_dir / "players.json").write_text(
            json.dumps(players_snapshot, indent=2), encoding="utf-8"
        )
        (tmp_dir / "fixtures.json").write_text(
            json.dumps(fixtures_data, indent=2), encoding="utf-8"
        )
        (tmp_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        # Atomic-style rename so partial snapshots are never left in data/snapshots/.
        tmp_dir.rename(target_dir)
    except Exception:
        if tmp_dir.exists():
            for child in tmp_dir.iterdir():
                child.unlink(missing_ok=True)
            tmp_dir.rmdir()
        raise

    print(f"Saved FPL snapshot to: {target_dir}")
    return target_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch a daily FPL API snapshot.")
    parser.add_argument(
        "--snapshots-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "snapshots",
        help="Directory where timestamped snapshot folders are stored.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fetch a new snapshot even if one already exists for today.",
    )
    args = parser.parse_args()

    try:
        save_snapshot(args.snapshots_dir, force=args.force)
        return 0
    except requests.RequestException as exc:
        print(f"FPL API request failed: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"Failed to save snapshot: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
