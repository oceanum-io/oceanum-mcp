#!/usr/bin/env python
"""Vendor the semantic sidecars from datasource-description (oceanum-mcp#43).

The sidecars (semantic/<datasource_id>.yaml) and the aggregation profiles
(semantic/aggregation_profiles.yaml) live in oceanum-io/datasource-description,
which is their source of truth. This script bundles them into one JSON file
shipped with the package, so the server needs no YAML parser and no network
access to apply them.

Usage:
    python scripts/sync_semantic.py /path/to/datasource-description

Needs PyYAML (dev only). Re-run whenever a sidecar changes upstream and
commit the regenerated src/oceanum_mcp/semantic_data/catalogue.json.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

OUT = Path(__file__).resolve().parent.parent / "src/oceanum_mcp/semantic_data/catalogue.json"


def main(repo: str) -> int:
    root = Path(repo)
    semantic = root / "semantic"
    profiles = yaml.safe_load((semantic / "aggregation_profiles.yaml").read_text())
    sidecars = {}
    for path in sorted(semantic.glob("*.yaml")):
        if path.name == "aggregation_profiles.yaml":
            continue
        data = yaml.safe_load(path.read_text())
        sidecars[data["datasource_id"]] = data
    try:
        rev = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        rev = None
    bundle = {
        "source": "oceanum-io/datasource-description semantic/",
        "source_revision": rev,
        "profiles": profiles,
        "sidecars": sidecars,
    }
    OUT.write_text(json.dumps(bundle, indent=1, sort_keys=False) + "\n")
    print(f"wrote {len(sidecars)} sidecars to {OUT}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
