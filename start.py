#!/usr/bin/env python3
"""BeeChat'i tek komutla başlatır (Docker gerekmez; Windows, macOS, Linux).

    python start.py            # gerçek sistem (NVIDIA_API_KEY varsa ücretsiz mod da açılır)
    python start.py --demo     # anahtarsız demo (yerine konan basit modellerle)

Yaptıkları: .env dosyasını okur → anahtar varsa modelleri yoklar → indeks yoksa/eksikse kurar
(./qdrant_data; ilk seferde 4 çekirdekte ~20-30 dk) → web arayüzünü http://127.0.0.1:8000 adresinde açar.
Anahtar yoksa kullanıcılar sayfadaki Ayarlar'dan kendi sağlayıcılarının anahtarını girer.

Aynı ağdaki başka cihazlardan erişim için:  HOST=0.0.0.0 python start.py
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_env(path: Path) -> None:
    """Basit .env okuyucu: KEY=VALUE satırları; ortamda zaten tanımlı olanlar ezilmez."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


def check_deps() -> None:
    try:
        import fastapi, openai, qdrant_client, sentence_transformers, uvicorn  # noqa: F401, E401
    except ImportError:
        print("Bağımlılıklar kuruluyor (bir kez)…")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")])


def main() -> None:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    check_deps()
    host = os.environ.get("HOST", "127.0.0.1")
    port = os.environ.get("PORT", "8000")

    if "--demo" in sys.argv:
        os.environ["PORT"] = port
        print("Anahtarsız demo: embedding/rerank/LLM yerine basit yerel taklitler kullanılır.")
        subprocess.call([sys.executable, str(ROOT / "tools" / "demo_offline.py"), "--serve"])
        return

    load_env(ROOT / ".env")
    port = os.environ.get("PORT", port)
    if port_in_use(host, port):  # yoksa "hazır" denir ama eski ayarlarla çalışan eski sunucu yanıt verir
        sys.exit(f"{port} numaralı kapı kullanımda: BeeChat zaten açık olabilir. Önce onu kapatın "
                 "ya da .env dosyasına başka bir kapı yazın (ör. PORT=8001).")
    has_key = bool(os.environ.get("NVIDIA_API_KEY") or os.environ.get("LLM_API_KEY"))
    os.environ.setdefault("QDRANT_PATH", str(ROOT / "qdrant_data"))
    os.environ.setdefault("WEB_UI", "1")
    os.environ.setdefault("NVIDIA_RPM", "40")

    if not has_key:
        print("NVIDIA_API_KEY yok: ücretsiz mod kapalı, kullanıcılar sayfadaki Ayarlar'dan kendi model\n"
              "sağlayıcılarının anahtarını girer. Arama ve kaynak bulma yine yerelde çalışır.\n"
              "Ücretsiz modu açmak için .env içine NVIDIA_API_KEY=... yazın (build.nvidia.com).\n")
    elif os.environ.get("SKIP_DOCTOR") != "1":
        from rag import doctor
        chosen = doctor.run()
        if chosen is None:
            sys.exit("\nNVIDIA modellerine erişilemedi; yukarıdaki satırları kontrol edin. "
                     "(Anahtarsız deneme: python start.py --demo)")
        os.environ.update(chosen)
        print()

    if subprocess.call([sys.executable, "-m", "rag.run_index", "--check"]) != 0:
        print("İndeks kuruluyor: ilk seferde modeller indirilir ve ~10 bin madde vektörlenir\n"
              "(4 çekirdekte ~20-30 dk; bir kez yapılır, yarıda kalırsa kaldığı yerden devam eder)…")
        if subprocess.call([sys.executable, "-m", "rag.run_index"]) != 0:
            sys.exit("İndeks kurulamadı; yukarıdaki hatayı kontrol edin.")

    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app",
                               "--host", host, "--port", port, "--workers", "1"])
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # aşağıdaki finally sunucuyu da kapatır
    try:
        if wait_ready(url, server):
            print(f"\nBeeChat hazır: {url}   (durdurmak için Ctrl+C)\n")
            if os.environ.get("NO_BROWSER") != "1":
                webbrowser.open(url)
        elif server.poll() is None:
            print(f"\nSunucu 3 dk içinde yanıt vermedi; açılmaya devam ediyor olabilir: {url}\n")
        sys.exit(server.wait())
    except KeyboardInterrupt:
        pass
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait()


def port_in_use(host: str, port: str) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1" if host == "0.0.0.0" else host, int(port))) == 0


def wait_ready(url: str, proc: subprocess.Popen, timeout: float = 180) -> bool:
    """Sunucu açılıp modeller ve indeks belleğe yüklenene kadar bekler (ilk soru yavaş olmasın)."""
    import json
    import time
    import urllib.request
    end = time.monotonic() + timeout
    while time.monotonic() < end and proc.poll() is None:
        try:
            with urllib.request.urlopen(url + "/healthz", timeout=2) as r:
                if json.load(r).get("ready", True):
                    return True
        except OSError:
            pass
        time.sleep(0.5)
    return False


if __name__ == "__main__":
    main()
