"""Build a portable, inspected source ZIP with hashes; exclude all user data."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = {
    "manifest.json",
    "popup.html",
    "popup.js",
    "popup.css",
    "shared.js",
    "languages.json",
    "package.json",
    "package-lock.json",
}
FILES = {
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    "Procfile",
    "app.json",
    ".python-version",
    ".slugignore",
    ".dockerignore",
    ".gitignore",
    ".env.example",
}
DIRS = {"services", "ml", "configs", "infra", "scripts", "docs", "tests", ".github"}


def main():
    output = ROOT / "dist/record-heroku-1.0.0.zip"
    output.parent.mkdir(exist_ok=True)
    members = []
    candidates = []
    for base, directories, filenames in os.walk(ROOT):
        directories[:] = [
            name
            for name in directories
            if name
            not in {
                "node_modules",
                "__pycache__",
                ".venv",
                ".git",
                ".pytest_cache",
                ".ruff_cache",
                "dist",
                "data",
                "artifacts",
            }
        ]
        candidates.extend(Path(base) / name for name in filenames)
    for path in sorted(candidates):
        relative = path.relative_to(ROOT)
        parts = relative.parts
        if any(
            part in {"node_modules", "__pycache__", ".venv", ".git", ".pytest_cache", ".ruff_cache"}
            for part in parts
        ):
            continue
        include = (len(parts) == 1 and path.name in FILES) or parts[0] in DIRS
        include |= (
            len(parts) >= 3
            and parts[:2] == ("packages", "extension")
            and (parts[2] in RUNTIME or parts[2] == "tests")
        )
        if include:
            members.append((relative.as_posix(), path.read_bytes()))
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in members}
    manifest = {
        "version": "1.0.0",
        "files": hashes,
        "excluded": [
            "credentials",
            "databases",
            "user content",
            "model weights",
            "node_modules",
            "virtualenv",
        ],
    }
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members:
            archive.writestr(name, data)
        archive.writestr("release-manifest.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        assert {
            "Procfile",
            "app.json",
            "requirements.txt",
            "services/api/main.py",
            "packages/extension/manifest.json",
        } <= names
        assert not any(
            name.endswith((".sqlite3", ".env")) or "node_modules/" in name for name in names
        )
    print(
        json.dumps(
            {
                "artifact": str(output),
                "files": len(members),
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
