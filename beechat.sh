#!/bin/sh
# BeeChat — macOS/Linux: ./beechat.sh   (ilk açılışta kurulum yapar)
set -e
cd "$(dirname "$0")"
if [ ! -f .venv/.kuruldu ]; then
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {
    echo "Python 3.11 veya üstü gerekli: https://www.python.org/downloads/"; exit 1; }
  echo "Kurulum yapılıyor (bir kez)…"
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/.kuruldu
fi
exec .venv/bin/python start.py "$@"
