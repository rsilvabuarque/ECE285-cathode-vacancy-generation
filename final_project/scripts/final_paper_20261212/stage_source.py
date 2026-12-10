"""Verify the archived execution source and the installable instructor package."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def verify(path, expected):
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sha != expected:
        raise ValueError(f"Source differs from executed version: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Copy the verified fit package into a fresh directory")
    args = parser.parse_args()
    manifest = json.loads((HERE / "source_manifest.json").read_text())
    expected = dict(manifest["reused_package_files"])
    for name, entry in manifest["files"].items():
        verify(HERE / "archive" / name, entry["sha256"])
        if name.startswith("source_project/src/"):
            expected[str(Path(name).relative_to("source_project"))] = entry["sha256"]
    upstream = json.loads((PROJECT / "artifacts/reference_protocols/implementation.json").read_text())
    for name, checksum in upstream["files"].items():
        verify(PROJECT / name, checksum)
        if name.startswith("src/"):
            expected[name] = checksum
    included = sorted((PROJECT / "src").rglob("*.py"))
    for path in included:
        verify(path, expected[str(path.relative_to(PROJECT))])
    for name in manifest["files"]:
        if name.startswith("source_project/src/"):
            assert (PROJECT / Path(name).relative_to("source_project")).is_file(), name
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=False)
        for path in included:
            target = args.output / path.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        shutil.copyfile(HERE / "source_manifest.json", args.output / "source_manifest.json")
    print(f"Verified {len(manifest['files'])} archived implementation files and {len(included)} installed source modules.")


if __name__ == "__main__":
    main()
