#!/usr/bin/env python3
"""
Kullanım:
  python -m rag.run_index              # indeksi kur; yarıda kaldıysa yalnızca eksikleri ekler
  python -m rag.run_index --recreate   # koleksiyonu silip sıfırdan kur
  python -m rag.run_index --check      # indeks tamsa 0, eksikse 1 ile çıkar

Qdrant: QDRANT_PATH=./qdrant_data (sunucusuz, dosya) veya QDRANT_URL=http://localhost:6333
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag.indexer import build_index, index_status  # noqa: E402

if __name__ == "__main__":
    if "--check" in sys.argv:
        missing, total = index_status()
        print(f"İndeks: {total - missing}/{total} kayıt")
        sys.exit(1 if missing else 0)
    build_index(recreate="--recreate" in sys.argv)
