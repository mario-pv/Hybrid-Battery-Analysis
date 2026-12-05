#!/usr/bin/env python3
"""Create a fresh, allowlisted source-only public release snapshot.

Usage:
  python release-tooling/export_public_snapshot.py C:/path/to/new-release-dir

The destination must be outside the repository and must not already exist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST_RELATIVE = PurePosixPath("release-tooling/public-release-manifest.json")
GENERATED_MANIFEST = "PUBLIC_RELEASE_MANIFEST.json"


class ExportError(Exception):
    """An unsafe or incomplete export request."""


def repository_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f"Cannot read release manifest: {exc}") from exc
    entries = data.get("include")
    if not isinstance(entries, list) or not entries:
        raise ExportError("Manifest 'include' must be a non-empty list")
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, str):
            raise ExportError("Manifest paths must be strings")
        rel = PurePosixPath(entry)
        if rel.is_absolute() or ".." in rel.parts or "\\" in entry or not entry:
            raise ExportError(f"Unsafe manifest path: {entry!r}")
        if entry in seen:
            raise ExportError(f"Duplicate manifest path: {entry}")
        seen.add(entry)
    if str(MANIFEST_RELATIVE) not in seen:
        raise ExportError("Manifest must include itself")
    return data


def _within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def export_snapshot(root: Path, destination: Path) -> dict[str, Any]:
    root = root.resolve(strict=True)
    manifest_path = root.joinpath(*MANIFEST_RELATIVE.parts)
    manifest = load_manifest(manifest_path)
    dest = destination.expanduser().resolve(strict=False)

    if _within(dest, root) or dest == root:
        raise ExportError("Destination must be outside the repository")
    if dest.exists() or dest.is_symlink():
        raise ExportError("Destination must not already exist (fresh output only)")
    if not dest.parent.is_dir():
        raise ExportError("Destination parent directory must already exist")

    sources: list[tuple[str, Path]] = []
    for rel_text in manifest["include"]:
        rel = PurePosixPath(rel_text)
        source = root.joinpath(*rel.parts)
        # Reject symlink traversal at every component, not only a final symlink.
        cursor = root
        for part in rel.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise ExportError(f"Refusing symlinked source path: {rel_text}")
        if not source.is_file():
            raise ExportError(f"Allowlisted source is missing or not a file: {rel_text}")
        sources.append((rel_text, source))

    # No destination mutation happens until the full allowlist has been validated.
    dest.mkdir(parents=False)
    copied: list[dict[str, Any]] = []
    try:
        for rel_text, source in sources:
            target = dest.joinpath(*PurePosixPath(rel_text).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            copied.append({"path": rel_text, "sha256": digest, "bytes": target.stat().st_size})
        generated = {
            "schema_version": 1,
            "source_manifest": str(MANIFEST_RELATIVE),
            "file_count": len(copied),
            "files": copied,
            "python_dependency_lock": manifest.get("python_dependency_lock"),
            "notice": "Source snapshot only; no Git history, telemetry, model weights, or user runtime data included.",
        }
        (dest / GENERATED_MANIFEST).write_text(
            json.dumps(generated, indent=2) + "\n", encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return generated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="fresh directory outside the repository")
    args = parser.parse_args(argv)
    try:
        result = export_snapshot(repository_root(), args.destination)
    except (ExportError, OSError) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 2
    print(f"Exported {result['file_count']} allowlisted files to {args.destination.resolve()}")
    print(f"Manifest: {args.destination.resolve() / GENERATED_MANIFEST}")
    print(f"Python lock: {result['python_dependency_lock']['filename']} (included)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
