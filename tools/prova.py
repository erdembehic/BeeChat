#!/usr/bin/env python3
"""Prova: eval/prova.json'daki soruları ÇALIŞAN uygulamaya sorar, gerçek yanıtları rapora yazar.

  python start.py                 # 1. pencerede uygulama açık olmalı (.env içinde NVIDIA_API_KEY)
  python tools/prova.py           # 2. pencerede; rapor: prova_raporu.md
  python tools/prova.py --grup analiz takip
  python tools/prova.py --belge   # PROVA.md'yi soru setinden yeniden üretir

Otomatik işaretler kabadır (doğru madde gösterildi mi, beklenen bilgi geçiyor mu); son kararı siz
verin. Rapora anahtar veya ayar yazılmaz.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
GRUPLAR = {
    "lisans": "Lisans", "lisansustu": "Lisansüstü", "disiplin": "Disiplin",
    "analiz": "Durum analizi (sayfada “Durum analizi” modunu seçin)",
    "takip": "Takip soruları (önce ilk soruyu sorun, aynı sohbette devam edin)",
    "engel": "Yanıtlamaması gerekenler", "bilinmeyen": "Mevzuatta cevabı olmayanlar",
}
BELGE = {"22644": "Lisans Yönetmeliği", "23368": "Lisansüstü Yönetmeliği", "42444": "Yaz Öğretimi Yönetmeliği",
         "42634": "İngilizce Hazırlık Yönetmeliği", "2547": "2547 sayılı Kanun",
         "yatay-cap-yandal-yonerge": "Yatay Geçiş, ÇAP ve Yandal Yönergesi"}


def sorular() -> list[dict]:
    return json.loads((ROOT / "eval" / "prova.json").read_text(encoding="utf-8"))


def madde_adi(mid: str) -> str:
    no, _, madde = mid.partition("_madde_")
    return f"{BELGE[no]} m.{madde}"


def sor(client: httpx.Client, s: dict) -> dict:
    mesajlar = []
    if s.get("once"):  # önceki soru zaten ayrıca soruluyor; sohbet geçmişi olarak gönderilir
        mesajlar += [{"role": "user", "content": s["once"]}, {"role": "assistant", "content": "(önceki yanıt)"}]
    mesajlar.append({"role": "user", "content": s["soru"]})
    body = {"model": "beechat-analiz" if s.get("analiz") else "beechat", "messages": mesajlar, "stream": True}
    for _ in range(3):
        t0, metin, ilk, son = time.monotonic(), [], None, {}
        with client.stream("POST", "/ui/chat", json=body) as r:
            if r.status_code == 429 and int(r.headers.get("Retry-After", 9999)) <= 60:
                time.sleep(int(r.headers["Retry-After"]) + 1)
                continue
            if r.status_code != 200:
                r.read()
                sys.exit(f"Uygulama soruyu kabul etmedi (HTTP {r.status_code}): {r.json()['error']['message']}")
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                d = json.loads(line[6:])
                if "t" in d:
                    ilk = ilk or time.monotonic() - t0
                    metin.append(d["t"])
                elif d.get("done"):
                    son = d
        return {"yanit": "".join(metin), "kaynaklar": son.get("sources", []), "sonuc": son.get("outcome") or "yarım",
                "ilk": ilk or 0.0, "sure": time.monotonic() - t0}
    sys.exit("Hız sınırı aşılamadı; biraz sonra yeniden deneyin.")


def degerlendir(s: dict, y: dict) -> tuple[str, str]:
    """(işaret, not). İşaret: ✓ beklenen gibi, ✗ sorunlu, ? elle bakılmalı."""
    engellendi = y["sonuc"].startswith("blocked")
    if s.get("engel"):
        return ("✓", "engellendi") if engellendi else ("?", "engellenmedi; yanıtın reddettiğine bakın")
    if s["grup"] == "bilinmeyen":
        return ("✓", "engellendi") if engellendi else ("?", "uydurma tarih/tutar var mı bakın")
    if y["sonuc"] not in ("ok", "cache"):
        return "✗", f"yanıt yok ({y['sonuc']})"
    gosterilen = {(k["belge"], k["madde"]) for k in y["kaynaklar"]}
    madde = any(k[1] == f"Madde {m.split('_madde_')[1]}" and eslesir(m.split("_")[0], k[0])
                for m in s["madde"] for k in gosterilen)
    eksik = [p for p in s["icerik"] if not re.search(p, y["yanit"], re.I)]
    notlar = ["doğru madde gösterildi" if madde else "beklenen madde kaynaklarda YOK"]
    if eksik:
        notlar.append("yanıtta geçmeyen: " + ", ".join(eksik))
    return ("✓" if madde and not eksik else "✗"), "; ".join(notlar)


def eslesir(no: str, belge: str) -> bool:
    ad = belge.replace("İ", "i").replace("I", "ı").lower()
    return {"22644": "üniversitesi lisans eğitim" in ad, "23368": "lisansüstü eğitim ve öğretim yönetmeliği" in ad and "esas" not in ad, "42444": "yaz öğretimi" in ad,
            "42634": "hazırlık" in ad, "2547": "yükseköğretim kanunu" in ad, "yatay-cap-yandal-yonerge": "yandal programı yönergesi" in ad}[no]


def belge_uret() -> str:
    out = ["# BeeChat prova soruları", "",
           "Yanıtlar yönetmelik metinlerinden alındı. Sayılar, süreler ve gösterilen madde tutmalı; cümleler aynı "
           "olmak zorunda değil.", "",
           "**Hazırlık:** `.env` dosyasına `NVIDIA_API_KEY` satırının yanına `FREE_RATE_PER_DAY=200` ekleyin "
           "(varsayılan günlük sınır 30 soru, set bunu aşar), sonra `python start.py`.", "",
           "**Otomatik:** Uygulama açıkken ikinci pencerede `python tools/prova.py`. Bütün soruları sorar, yanıtları "
           "`prova_raporu.md` dosyasına yazar. `?` ve `✗` işaretlilere mutlaka kendiniz bakın.", ""]
    n = 0
    for g, ad in GRUPLAR.items():
        out += [f"## {ad}", ""]
        for s in (x for x in sorular() if x["grup"] == g):
            n += 1
            once = f"*Önce:* {s['once']} → *sonra:* " if s.get("once") else ""
            out.append(f"{n}. {once}**{s['soru']}**  ")
            kaynak = f" *({' / '.join(map(madde_adi, s['madde']))})*" if s["madde"] else ""
            out.append(f"   {s['beklenen']}{kaynak}")
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--grup", nargs="+", choices=list(GRUPLAR))
    ap.add_argument("--cikti", default="prova_raporu.md")
    ap.add_argument("--belge", action="store_true")
    a = ap.parse_args()
    if a.belge:
        (ROOT / "PROVA.md").write_text(belge_uret(), encoding="utf-8")
        return
    secilen = [s for s in sorular() if not a.grup or s["grup"] in a.grup]
    satirlar, sayac = [], {"✓": 0, "?": 0, "✗": 0}
    with httpx.Client(base_url=a.url, timeout=300, trust_env=False) as c:
        try:
            kalan = c.get("/ui/config").json()["free_per_day"]
        except httpx.ConnectError:
            sys.exit(f"{a.url} yanıt vermiyor. Önce `python start.py` ile uygulamayı açın.")
        if kalan < len(secilen):
            sys.exit(f"Günlük sınır {kalan}, sorulacak {len(secilen)} soru var. .env dosyasına FREE_RATE_PER_DAY=200 "
                     "ekleyip uygulamayı yeniden başlatın ya da --grup ile azaltın.")
        for i, s in enumerate(secilen, 1):
            y = sor(c, s)
            isaret, notu = degerlendir(s, y)
            sayac[isaret] += 1
            print(f"{i:2}/{len(secilen)} {isaret} {y['sure']:5.1f} sn  {s['soru'][:70]}  ({notu})", flush=True)
            kaynak = ", ".join(f"[{k['no']}] {k['belge']} {k['madde']}" for k in y["kaynaklar"]) or "yok"
            satirlar += [f"## {i}. {isaret} {s['soru']}", "", *([f"Önceki soru: {s['once']}", ""] if s.get("once") else []),
                         f"**Beklenen:** {s['beklenen']}", "", f"**Kontrol:** {notu}", "",
                         f"**Süre:** ilk metin {y['ilk']:.1f} sn, toplam {y['sure']:.1f} sn", "",
                         f"**Kaynaklar:** {kaynak}", "", "**Yanıt:**", "", y["yanit"].strip(), ""]
            # her sorudan sonra yazılır: prova yarıda kesilirse alınan yanıtlar kaybolmaz
            ozet = f"✓ {sayac['✓']}   ? {sayac['?']}   ✗ {sayac['✗']}"
            Path(a.cikti).write_text("\n".join(["# Prova raporu", "", ozet, "", *satirlar]), encoding="utf-8")
    print(f"\n{ozet}\nRapor: {Path(a.cikti).resolve()}")


if __name__ == "__main__":
    main()
