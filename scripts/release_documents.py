"""Stage only documents matching the verified release tag."""

import re
import shutil
import subprocess
import sys
from pathlib import Path


def stage_documents(tag: str, destination: Path, docs: Path = Path("docs")) -> None:
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise ValueError("Expected a version tag such as v1.0.0")
    version = tag[1:]
    files = []
    for suffix in ("", ".zh-CN"):
        notes = docs / f"RELEASE_NOTES_{version}{suffix}.md"
        pdf = docs / f"USER_MANUAL{suffix}.pdf"
        if notes.read_text(encoding="utf-8").splitlines()[0].strip() != f"# GMXBUILDER {version}":
            raise ValueError(f"Release notes do not match {tag}: {notes}")
        first_page = subprocess.check_output(
            ["pdftotext", "-f", "1", "-l", "1", str(pdf), "-"], text=True
        )
        versions = set(re.findall(r"\b[0-9]+\.[0-9]+\.[0-9]+\b", first_page))
        if versions != {version}:
            raise ValueError(f"Manual cover does not match {tag}: {pdf}")
        files.extend((notes, pdf))
    destination.mkdir(parents=True, exist_ok=True)
    for path in files:
        shutil.copy2(path, destination / path.name)


if __name__ == "__main__":
    stage_documents(sys.argv[1], Path(sys.argv[2]))
