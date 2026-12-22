#!/usr/bin/env python3
"""Sunum paketi: commit'lenmiş kod + kurulu indeks → dist/BeeChat-<commit>.zip

İndeks pakette olduğu için hedef bilgisayarda ~25 dakikalık indeksleme beklenmez. Modeller (~1,5 GB)
ilk açılışta Hugging Face'ten iner. .env ve diğer yerel dosyalar pakete girmez (git archive).
Çalıştırmadan önce BeeChat'i kapatın.
"""
import os
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "qdrant_data"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main() -> None:
    if git("status", "--porcelain"):
        sys.exit("Commit'lenmemiş değişiklik var; paket yalnızca commit'lenmiş kodu içerir.")
    if subprocess.call([sys.executable, "-m", "rag.run_index", "--check"], cwd=ROOT,
                       env={**os.environ, "QDRANT_PATH": str(INDEX)}) != 0:
        sys.exit("İndeks eksik: önce `python start.py` ile kurun.")
    name = f"BeeChat-{git('rev-parse', '--short', 'HEAD')}"
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    out = dist / f"{name}.zip"
    subprocess.check_call(["git", "archive", "--format=zip", "--prefix=BeeChat/", "-o", str(out), "HEAD"], cwd=ROOT)
    with zipfile.ZipFile(out, "a", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(INDEX.rglob("*")):
            if f.is_file() and f.name != ".lock":
                if f.suffix == ".sqlite":
                    with sqlite3.connect(f) as db:
                        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
                z.write(f, Path("BeeChat/qdrant_data") / f.relative_to(INDEX))
    print(f"{out}  ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
