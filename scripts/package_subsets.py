"""Package v1 subsets + manifest.json + tokenizer for manual Kaggle Dataset upload (NO upload)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_tokenizer_dir(tok_src: Path, out_dir: Path) -> dict[str, str]:
    src = Path(tok_src)
    if not src.is_dir():
        raise FileNotFoundError(f"Missing tokenizer directory: {src}")
    files = sorted(p for p in src.iterdir() if p.is_file())
    if not files:
        raise FileNotFoundError(f"No tokenizer files found in: {src}")

    dst = out_dir / "tokenizer"
    dst.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, str] = {}
    for fsrc in files:
        fdst = dst / fsrc.name
        shutil.copy2(fsrc, fdst)
        src_sha = _sha256_file(fsrc)
        dst_sha = _sha256_file(fdst)
        if src_sha != dst_sha:
            raise ValueError(f"Copied tokenizer SHA-256 mismatch for {fsrc.name}: {src_sha} != {dst_sha}")
        file_hashes[fsrc.name] = dst_sha

    manifest = {
        "source_dir": str(src),
        "files": file_hashes,
    }
    (out_dir / "tokenizer_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return file_hashes


def package_subsets_dir(
    src_dir: Path,
    out_dir: Path,
    *,
    tokenizer_dir: Path | None = Path("models/bilge-9b-tokenizer-plain"),
) -> dict[str, Any]:
    """Copy `manifest.json`, verified subsets, and tokenizer + `tokenizer_manifest.json`."""
    src_path = Path(src_dir)
    out_path = Path(out_dir)
    manifest_src = src_path / "manifest.json"
    if not manifest_src.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {src_path}")

    manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
    expected_map: dict[str, str] = manifest.get("output_sha256") or {}
    if not expected_map:
        raise ValueError(f"No output_sha256 entries found in {manifest_src}")

    # Verify source files BEFORE copying
    for fname, exp_sha in sorted(expected_map.items()):
        fsrc = src_path / fname
        if not fsrc.is_file():
            raise FileNotFoundError(f"Missing subset file: {fsrc}")
        actual = _sha256_file(fsrc)
        if actual != exp_sha:
            raise ValueError(f"Source SHA-256 mismatch for {fname}: expected {exp_sha}, got {actual}.")

    if tokenizer_dir is not None and not Path(tokenizer_dir).is_dir():
        raise FileNotFoundError(f"Missing tokenizer directory: {tokenizer_dir}")

    out_path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest_src, out_path / "manifest.json")
    for fname, exp_sha in sorted(expected_map.items()):
        fdst = out_path / fname
        shutil.copy2(src_path / fname, fdst)
        copied_sha = _sha256_file(fdst)
        if copied_sha != exp_sha:
            raise ValueError(f"Copied SHA-256 mismatch for {fname}: expected {exp_sha}, got {copied_sha}.")

    tok_count = 0
    if tokenizer_dir is not None:
        tok_hashes = _copy_tokenizer_dir(Path(tokenizer_dir), out_path)
        tok_count = len(tok_hashes)

    return {
        "src_dir": str(src_path),
        "out_dir": str(out_path),
        "verified_files": len(expected_map),
        "tokenizer_files": tok_count,
        "version": manifest.get("version"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Package v1 subsets + tokenizer for Kaggle upload (does NOT upload).")
    parser.add_argument("--src", type=Path, default=Path("data/processed/subsets/v1"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("models/bilge-9b-tokenizer-plain"))
    parser.add_argument("--out", type=Path, default=Path("outputs/kaggle_upload/bilge-cot-subsets-v1"))
    args = parser.parse_args()

    res = package_subsets_dir(args.src, args.out, tokenizer_dir=args.tokenizer_dir)
    print(
        f"Packaged {res['verified_files']} verified subset files (+ manifest.json) "
        f"and {res['tokenizer_files']} tokenizer files (+ tokenizer_manifest.json) "
        f"-> {res['out_dir']} (no upload performed)."
    )


if __name__ == "__main__":
    main()
