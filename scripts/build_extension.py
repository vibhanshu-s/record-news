"""Validate and package runtime extension assets only."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "packages" / "extension"
ASSETS = ["manifest.json", "popup.html", "popup.css", "popup.js", "shared.js", "languages.json"]


def main() -> None:
    manifest = json.loads((SOURCE / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 3
    assert (SOURCE / "languages.json").read_bytes() == (
        ROOT / "services/i18n/languages.json"
    ).read_bytes(), "language catalogs differ"
    output = ROOT / "dist" / f"record-extension-{manifest['version']}.zip"
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ASSETS:
            archive.write(SOURCE / name, name)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(ASSETS)
    print(output)


if __name__ == "__main__":
    main()
