"""Download historical FPL merged_gw.csv files (2021-22..2025-26) from vaastav/Fantasy-Premier-League."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import requests

SEASONS: tuple[str, ...] = ("2021-22", "2022-23", "2023-24", "2024-25", "2025-26")
RAW_URL_TEMPLATE: str = (
    "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/"
    "master/data/{season}/gws/merged_gw.csv"
)
USER_AGENT: str = "fpl-points-predictor/1.0 (historical-data-downloader)"
REQUEST_TIMEOUT_SECONDS: int = 30


def download_season_csv(
    season: str,
    raw_dir: Path,
    session: requests.Session | None = None,
    force: bool = False,
) -> tuple[Path, bool]:
    """Download merged_gw.csv for one season into `raw_dir/<season>/merged_gw.csv`.

    Returns `(dest_path, downloaded)` where `downloaded` is False when an existing
    non-empty file is skipped.
    """
    dest = raw_dir / season / "merged_gw.csv"
    if not force and dest.is_file() and dest.stat().st_size > 0:
        return dest, False

    url = RAW_URL_TEMPLATE.format(season=season)
    own_session = session is None
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", USER_AGENT)

    try:
        resp = sess.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
        resp.raise_for_status()
        content = resp.content
        if not content or b"," not in content[:2048]:
            raise ValueError(f"Downloaded payload from {url} does not look like a valid CSV.")
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Failed to download {season} merged_gw.csv from {url}: {exc}"
        ) from exc
    finally:
        if own_session:
            sess.close()

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".csv.tmp")
    tmp_path.write_bytes(content)
    tmp_path.replace(dest)
    return dest, True


def download_all(
    raw_dir: Path,
    seasons: Sequence[str] = SEASONS,
    force: bool = False,
) -> list[Path]:
    """Download all requested seasons, skipping existing non-empty files unless `force=True`."""
    saved: list[Path] = []
    with requests.Session() as session:
        session.headers.update({"User-Agent": USER_AGENT})
        for season in seasons:
            dest, downloaded = download_season_csv(
                season=season,
                raw_dir=raw_dir,
                session=session,
                force=force,
            )
            size_mb = dest.stat().st_size / (1024 * 1024)
            if downloaded:
                print(f"[{season}] Downloaded {dest} ({size_mb:.2f} MB)")
            else:
                print(f"[{season}] Skipping existing file {dest} ({size_mb:.2f} MB)")
            saved.append(dest)
    return saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download merged_gw.csv for 2021-22..2025-26 from vaastav/Fantasy-Premier-League."
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=list(SEASONS),
        help=f"Seasons to download (default: {' '.join(SEASONS)}).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "raw",
        help="Target directory for raw season folders (default: data/raw).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        download_all(raw_dir=args.raw_dir, seasons=args.seasons, force=args.force)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
