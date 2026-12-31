"""Offline tests verifying docs/app.js TEAM_KIT_COLORS covers all current-season teams."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from src.predict import LIVE_SEASON

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_JS_PATH = REPO_ROOT / "docs" / "app.js"
INDEX_HTML_PATH = REPO_ROOT / "docs" / "index.html"
KITS_HTML_PATH = REPO_ROOT / "docs" / "kits.html"

VALID_PATTERNS = frozenset({"solid", "vertical stripes", "hoops", "halves", "sash"})


def parse_team_kit_colors(app_js_text: str) -> dict[str, dict[str, str]]:
    """Extract `TEAM_KIT_COLORS` entries and fields from docs/app.js without executing JS."""
    match = re.search(r"const\s+TEAM_KIT_COLORS\s*=\s*\{(?P<body>.*?)\n\};", app_js_text, flags=re.DOTALL)
    if not match:
        raise AssertionError("Could not locate `const TEAM_KIT_COLORS = { ... };` in docs/app.js")

    entries: dict[str, dict[str, str]] = {}
    entry_re = re.compile(r"^\s*([A-Z]{2,4})\s*:\s*\{([^}]+)\}", flags=re.MULTILINE)
    field_re = re.compile(r'(\w+)\s*:\s*"([^"]*)"')
    for m in entry_re.finditer(match.group("body")):
        code = m.group(1)
        fields = {fm.group(1): fm.group(2) for fm in field_re.finditer(m.group(2))}
        entries[code] = fields
    return entries


class TestKitColors(unittest.TestCase):
    """Verify TEAM_KIT_COLORS definitions, pattern validity, and current-season team coverage."""

    def test_team_kit_colors_schema_and_patterns_valid(self) -> None:
        entries = parse_team_kit_colors(APP_JS_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(entries), 20)
        for code, spec in entries.items():
            self.assertIn("primary", spec, f"{code} missing primary color")
            self.assertIn("secondary", spec, f"{code} missing secondary color")
            self.assertIn("pattern", spec, f"{code} missing pattern")
            self.assertIn(spec["pattern"], VALID_PATTERNS, f"{code} has unsupported pattern {spec['pattern']!r}")

    def test_kits_gallery_exists_and_is_not_linked_in_main_nav(self) -> None:
        self.assertTrue(KITS_HTML_PATH.is_file(), "docs/kits.html must exist")
        index_html = INDEX_HTML_PATH.read_text(encoding="utf-8")
        self.assertNotIn("kits.html", index_html, "docs/kits.html must not be linked from docs/index.html")

    def test_all_live_bootstrap_team_short_names_have_kit_entries(self) -> None:
        bs_path = REPO_ROOT / "data" / "live_cache" / LIVE_SEASON / "bootstrap_static.json"
        if not bs_path.is_file():
            # Fallback to any cached season if LIVE_SEASON cache is absent
            candidates = sorted((REPO_ROOT / "data" / "live_cache").glob("*/bootstrap_static.json"))
            if not candidates:
                self.skipTest("No data/live_cache/<season>/bootstrap_static.json present")
            bs_path = candidates[-1]

        bootstrap = json.loads(bs_path.read_text(encoding="utf-8"))
        teams = bootstrap.get("teams", [])
        self.assertGreater(len(teams), 0)

        entries = parse_team_kit_colors(APP_JS_PATH.read_text(encoding="utf-8"))
        missing = [
            f"{t.get('short_name')} ({t.get('name')})"
            for t in teams
            if str(t.get("short_name", "")).strip().upper() not in entries
        ]
        self.assertEqual(missing, [], f"Missing TEAM_KIT_COLORS entries for: {missing}")


if __name__ == "__main__":
    unittest.main()
