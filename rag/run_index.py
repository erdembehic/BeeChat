#!/usr/bin/env python3
"""
Kullanım:
  # Yerel Qdrant (geliştirme):
  docker run -d -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant

  python -m rag.run_index              # indeksi kur / güncelle
  python -m rag.run_index --recreate   # koleksiyonu silip sıfırdan kur
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rag.indexer import build_index

if __name__ == "__main__":
    build_index(recreate="--recreate" in sys.argv)
