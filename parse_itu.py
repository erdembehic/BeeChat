#!/usr/bin/env python3
"""İTÜ'nün kendi sitelerindeki Senato esasları, yönergeler ve enstitü rehberleri → itu/<ad>.txt → parsed_itu/<ad>.json

  python parse_itu.py --indir      # sayfaları indirir, itu/*.txt dosyalarını yeniler, sonra ayrıştırır (bs4, lxml gerekir)
  python parse_itu.py              # yalnızca itu/*.txt → parsed_itu/*.json

Resmî Gazete yönetmelikleri ayrıntının çoğunu "Senato tarafından belirlenir" diyerek bu belgelere bırakır.
sis.itu.edu.tr ara sertifikasını göndermiyorsa zinciri tamamlayan paketi ITU_CA_BUNDLE ile verin; doğrulama kapatılmaz."""
from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import subprocess
import tempfile
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TXT, OUT = ROOT / "itu", ROOT / "parsed_itu"
SIS = "https://www.sis.itu.edu.tr/TR/mevzuat/"
LEE = "https://lee.itu.edu.tr/"
U = "İSTANBUL TEKNİK ÜNİVERSİTESİ "

# ad: (tür, adres, başlık). Başlıklar belgelerin kendi başlığıdır; "esas" Senato kararı, "rehber" web sayfasıdır.
DOCS: dict[str, tuple[str, str, str]] = {
    "lisansustu-esaslar": ("esas", SIS + "lisansustu-esaslar.php", U + "LİSANSÜSTÜ EĞİTİM VE ÖĞRETİM YÖNETMELİĞİ SENATO ESASLARI"),
    "ingilizce-sinavlar": ("esas", SIS + "ingilizce-gecerli-sinavlar.php", U + "GEÇERLİ İNGİLİZCE SINAVLAR VE MİNİMUM PUANLARI"),
    "masterbee-esaslar": ("esas", SIS + "masterBee-butunlesik-program-esaslari.php", U + "BÜTÜNLEŞİK YÜKSEK LİSANS (MASTERBEE) PROGRAMI UYGULAMA ESASLARI"),
    "doktora-yayin-tez": ("esas", LEE + "docs/librariesprovider66/mevzuatlar/yonergeler/doktora-tezlerinin-bilimsel-yayinlardan-hazirlanmasi.pdf", U + "DOKTORA TEZLERİNİN BİLİMSEL YAYINLARDAN HAZIRLANMASINA İLİŞKİN YÖNERGE"),
    "ders-basari-esaslar": ("esas", SIS + "ders-basari-olcme-ve-degerlendirme-senato-esaslari.php", U + "DERS BAŞARI ÖLÇME VE DEĞERLENDİRME SENATO ESASLARI"),
    "sinav-yonerge": ("esas", SIS + "sinav-uygulama-yonerge.php", U + "SINAV UYGULAMA YÖNERGESİ"),
    "mazeret-esaslar": ("esas", SIS + "mazeret-sinav-esaslar.php", U + "MAZERETLERİN KABULÜ VE MAZERET SINAVLARININ YAPILIŞ ESASLARI"),
    "azami-sure-esaslar": ("esas", SIS + "lisans-mezun-olamayan-esaslar.php", U + "AZAMİ ÖĞRETİM SÜRESİNİ TAMAMLAMASINA RAĞMEN MEZUN OLAMAYAN LİSANS SON SINIF ÖĞRENCİLERİ İÇİN YAPILACAK İŞLEMLERE İLİŞKİN ESASLAR"),
    "yatay-cap-yandal-yonerge": ("esas", SIS + "yatay-cap-yandal-yonerge.php", U + "LİSANS PROGRAMLARI YATAY GEÇİŞ, ÇİFT ANADAL PROGRAMI (ÇAP) VE YANDAL PROGRAMI YÖNERGESİ"),
    "muafiyet-intibak-yonerge": ("esas", SIS + "muafiyet-intibak-yonerge.php", U + "MUAFİYET VE İNTİBAK İŞLEMLERİ YÖNERGESİ"),
    "not-donusum-tablosu": ("esas", SIS + "muafiyet-intibak-not-donusum-tablo.php", U + "MUAFİYET VE İNTİBAK İŞLEMLERİ NOT DÖNÜŞÜM TABLOSU"),
    "beklemeli-hazirlik-esaslar": ("esas", SIS + "beklemeli-hazirlik-esaslar.php", U + "BEKLEMELİ ÖĞRENCİLER İÇİN 2. YIL İNGİLİZCE HAZIRLIK PROGRAMI UYGULAMA ESASLARI"),
    "staj-esaslar": ("esas", SIS + "staj-genel-esaslar.php", U + "STAJ GENEL ESASLARI"),
    "mezuniyet-staj-kosullar": ("esas", SIS + "mezuniyet-staj-kosullar.php", U + "MEZUNİYET TARİHLERİNDEN SONRA STAJINI TAMAMLAYAN ÖĞRENCİLERİN MEZUNİYETLERİ İLE İLGİLİ KOŞULLAR"),
    "tasarim-projesi-esaslar": ("esas", SIS + "bitirme-esaslar.php", U + "TASARIM PROJESİ / DİPLOMA PROJESİ ALINMASI, TESLİMİ VE SINAVI HAKKINDA SENATO ESASLARI"),
    "mikrokredi-esaslar": ("esas", SIS + "ders-plani-disi-faaliyet-kaydi-uygulama-esaslari.php", U + "DERS PLANI DIŞI FAALİYET KAYDI (MİKROKREDİ) UYGULAMA ESASLARI"),
    "uzaktan-egitim-esaslar": ("esas", SIS + "uzaktan-egitim-uygulama-esaslar.php", U + "UZAKTAN EĞİTİM İÇİN UYGULAMA ESAS VE USULLERİ"),
    "ozel-ogrenci-yonerge": ("esas", SIS + "ozel-ogrenci-yonerge.php", U + "ÖZEL ÖĞRENCİ YÖNERGESİ"),
    "erasmus-esaslar": ("esas", SIS + "erasmus-degisim-program-esaslar.php", U + "ERASMUS+ LİSANS DEĞİŞİM PROGRAMI SENATO ESASLARI"),
    "derece-esaslar": ("esas", SIS + "lisans-mezun-derece-esaslar.php", U + "ÖNLİSANS VE LİSANS MEZUNLARI DERECE BELİRLEME ESASLARI"),
    "diploma-yonerge": ("esas", SIS + "diploma-yonerge.php", U + "DİPLOMA, DİPLOMA DEFTERİ, SERTİFİKA İLE DİĞER BELGELERİN DÜZENLENMESİNE İLİŞKİN YÖNERGE"),
    "danismanlik-esaslar": ("esas", SIS + "ogrenci-danisman-esaslar.php", U + "LİSANS EĞİTİMİ ÖĞRENCİ DANIŞMANLIĞINA İLİŞKİN ESASLAR"),
    "ogrenci-dekanligi-yonerge": ("esas", SIS + "ogrenci-dekanligi-yonerge.php", U + "ÖĞRENCİ DEKANLIĞI YÖNERGESİ"),
    "ogrenci-konseyi-yonerge": ("esas", SIS + "ogrenci-konsey-yonerge.pdf", U + "ÖĞRENCİ KONSEYİ YÖNERGESİ"),
    "akademik-onur-sozu": ("esas", SIS + "akademik-onur-sozu-esaslar.php", U + "AKADEMİK ONUR SÖZÜ ESASLARI"),
    "yurtdisi-ogrenci-yonerge": ("esas", SIS + "lisans-yurtdisi-ogrenci-kabul-yonerge.php", U + "LİSANS PROGRAMLARINA YURT DIŞINDAN ÖĞRENCİ KABULÜNE İLİŞKİN BAŞVURU VE KAYIT-KABUL YÖNERGESİ"),
    "af-7592-esaslar": ("esas", SIS + "7592-af-senato-esaslari.pdf", U + "7592 SAYILI AF KANUNU SENATO UYGULAMA ESASLARI"),
    "rehber-lisansustu-basvuru": ("rehber", LEE + "adayogrenciler/lisansustu-basvuru", "İTÜ Lisansüstü Eğitim Enstitüsü rehberi: Lisansüstü başvuru"),
    "rehber-lisansustu-yatay-gecis": ("rehber", LEE + "adayogrenciler/yatay-gecis", "İTÜ Lisansüstü Eğitim Enstitüsü rehberi: Lisansüstü yatay geçiş"),
    "rehber-yuksek-lisans": ("rehber", LEE + "ogrenciler/yuksek-lisans", "İTÜ Lisansüstü Eğitim Enstitüsü rehberi: Yüksek lisans süreci"),
    "rehber-doktora": ("rehber", LEE + "ogrenciler/doktora/doktora-surecler", "İTÜ Lisansüstü Eğitim Enstitüsü rehberi: Doktora süreci"),
    "rehber-lisansustu-sss": ("rehber", LEE + "sss", "İTÜ Lisansüstü Eğitim Enstitüsü: Lisansüstü sık sorulan sorular"),
    "rehber-basvuru-sss": ("rehber", "https://www.sis.itu.edu.tr/onkayitlar/lisansustu/SSS.pdf", "İTÜ Öğrenci İşleri: Lisansüstü başvuruları sıkça sorulan sorular"),
}
# Yazı İşleri, SKS ve YÖK kaynaklı belgeler: itu/belgeler.json (ad, tur, url, baslik, senato, ocr, bolme, sutun)
EXTRA: dict[str, dict] = {d["ad"]: d for d in json.loads((TXT / "belgeler.json").read_text(encoding="utf-8"))}
DOCS |= {k: (d["tur"], d["url"], d["baslik"]) for k, d in EXTRA.items()}
WHOLE = {"beklemeli-hazirlik-esaslar", "mezuniyet-staj-kosullar", "derece-esaslar", "not-donusum-tablosu"}  # kısa, maddesiz
EXPIRED = {"af-7592-esaslar"}  # başvuru süresi 09.12.2026'da bitti: yalnızca af sorulursa öne çıkar
# Web sayfasında duran ama Senato metniyle çelişen yanıtlar alınmaz: (belge, sorunun içinde geçen metin, gerekçe)
GROUPS = {"rehber-yuksek-lisans": ["Ders aşaması", "Tez teslimi ve savunma"],  # adım numarası 1'e dönünce yeni aşama başlar
          "rehber-doktora": ["Ders ve yeterlik aşaması", "Tez izleme raporu süreci", "Tez savunma ve teslim süreci"]}
STALE = [
    ("rehber-lisansustu-sss", "tez aşamasına geçmek için ders şartı", "zorunlu ders oranı %50 yazıyor; Senato 19/11/2026-926 ile %40"),
    ("rehber-lisansustu-sss", "hangi sınavlardan başarılı olunması", "TOEFL için vakıf üniversitelerini de sayıyor; Senato 06.07.2023-838 yalnızca devlet"),
    ("rehber-lisansustu-basvuru", "Yurt içindeki sınav merkezlerinden alınan TOEFL", "aynı"),
]
SSS_ADLARI = {"Basvuru": "Başvuru", "YatayGecis": "Yatay geçiş", "IngilizceHazirlik": "İngilizce hazırlık",
              "BilimselHazirlik": "Bilimsel hazırlık", "Danisman": "Danışman", "Ders": "Ders", "YuksekLisansTez": "Yüksek lisans tezi",
              "DoktoraYeterlik": "Doktora yeterlik", "DoktoraTezIlerlemeRaporlari": "Doktora tez önerisi ve izleme raporları",
              "DoktoraTezTeslimi": "Doktora tez teslimi", "KayitDondurma": "Kayıt dondurma (izin)", "Askerlik": "Askerlik",
              "KayitSilme": "Kayıt silme"}

_MADDE = re.compile(r"^(?:\s|[•–-]\s)*(?P<g>geçici\s+)?madde\s*[-–:;,.]?\s*\[?(?P<no>\d+)\]?\s*(?:[-–—.:)]+\s*[-–—)]*|(?=\s*(?-i:[(“A-ZÇĞİÖŞÜ]|[a-zçğ]\)))|(?=\s*$))\s*(?P<rest>.*)$", re.I)
_BOLUM = re.compile(r"^\(?\s*(?:[A-ZÇĞİÖŞÜ]+(?: [A-ZÇĞİÖŞÜ]+)? (?:BÖLÜM|KISIM)|BÖLÜM [IVX]+)\s*\)?$", re.I)
_MARK = re.compile(r"^\s*(?:\(\d+\)|\d{1,2}\s*[.)-]\s*\D|[a-zçğıöşü]{1,2}\s*[.)]\s|[-•*]\s|\*|\(?[iıvx]+\))", re.I)
_AMEND = re.compile(r"\((?:değişik|ek|mülga)\s*(?:ibare|cümle)?\s*:[^()]*(?:\([^()]*\)[^()]*)*\)\s*[-–]?\s*", re.I)


# ── indirme ve düz metin ───────────────────────────────────────────────────

def fetch(name: str) -> bytes:
    """Belgeyi indirir; ITU_HAM klasöründe elle indirilmiş kopyası varsa onu kullanır (siteye erişim yoksa)."""
    if (ham := os.environ.get("ITU_HAM")) and (Path(ham) / name).exists():
        return (Path(ham) / name).read_bytes()
    url = DOCS[name][1]
    from urllib.parse import quote
    ctx = ssl.create_default_context(cafile=os.environ.get("ITU_CA_BUNDLE") or None)
    req = urllib.request.Request(quote(url, safe=":/%?=&"), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60, context=ctx) as r:  # noqa: S310
        return r.read()


def _sp(text: str) -> str:
    return re.sub(r"[ \t\r\n\xa0]+", " ", text).strip()


def table_lines(table) -> list[str]:
    """Her satır tek başına anlaşılsın: "Sınav: TOEFL iBT; Yüksek Lisans: 78 – 120" (birleşik hücreler açılır)."""
    grid: list[list[str]] = []
    span: dict[tuple[int, int], str] = {}
    for r, tr in enumerate(x for x in table.find_all("tr") if x.find_parent("table") is table):
        row: list[str] = []
        for cell in tr.find_all(["td", "th"], recursive=False):
            while (r, len(row)) in span:
                row.append(span[(r, len(row))])
            text = _sp(cell.get_text(" "))
            c0 = len(row)
            for c in range(int(cell.get("colspan") or 1)):
                row.append(text)
                for rr in range(1, int(cell.get("rowspan") or 1)):
                    span[(r + rr, c0 + c)] = text
        while (r, len(row)) in span:
            row.append(span[(r, len(row))])
        if any(row):
            grid.append(row)
    if len(grid) < 2:
        return [" ".join(x) for x in grid]
    head, out = grid[0], []
    for row in grid[1:]:
        out.append("; ".join(f"{h}: {v}" if h and h != v else v for h, v in zip(head + [""] * len(row), row) if v))
    return out


def html_lines(html: str, selector: str) -> list[str]:
    from bs4 import BeautifulSoup
    s = BeautifulSoup(html, "lxml")
    for x in s(["script", "style"]):
        x.decompose()
    box = max(s.select(selector), key=lambda x: len(x.get_text()))
    for t in [t for t in box.find_all("table") if not t.find("table") and len(t.find_all("tr")) > 1 and not t.find("p", class_="OrtaBalkBold")]:
        t.replace_with(s.new_string("\n\x02" + "\n\x02".join(table_lines(t)) + "\n"))
    for h in box.find_all(re.compile("^h[2-4]$")):  # h2 bölüm açar, alt başlıklar metinde kalır
        text = _sp(h.get_text(" "))
        h.replace_with(s.new_string(f"\n\x01{text}\n" if h.name == "h2" else f"\n\x04{text.rstrip(':')}:\n"))
    for br in box.find_all("br"):
        br.replace_with("\x03")
    for p in box.find_all(["p", "li", "div", "td"]):
        p.insert_before("\n\x04")
        p.insert_after("\n\x04")
    # Kaynak kodundaki satır sonları anlamsızdır; yalnızca blok ve <br> sınırları kalır
    raw = re.sub(r"\n(?![\x01\x02\x04])", " ", re.sub(r"\n\s*(?=[\x01\x02\x04])", "\n", box.get_text()))
    lines = []
    for block in raw.split("\n"):
        mark = block[:1] if block[:1] in "\x01\x02" else ""
        for i, part in enumerate(block.strip("\x01\x02\x04").split("\x03")):
            if t := _sp(part.replace("\x04", " ")):
                lines.append((mark or ("\x04" if i == 0 else "")) + t)
    return lines


def mark_numbered(lines: list[str]) -> list[str]:
    """"4.3 İhtiyaç Bursu" gibi kendi satırındaki numaralı başlıkları işaretler; sarılmış cümleler başlık sayılmaz."""
    out = []
    for x, after in zip(lines, [*lines[1:], ""]):
        m = _NUM.match(x)
        head = m and _is_heading(m["a"]) and len(m["a"]) <= 75 and ":" not in m["a"] and not after[:1].islower() and (
            "." in m["no"] or m["a"].isupper())
        out.append("\x01" + x if head else x)
    return out


def unwrap(lines: list[str]) -> list[str]:
    """Sayfa genişliğine göre bölünmüş satırları birleştirir. İşaret: \\x01 başlık, \\x02 tablo satırı, \\x04 yeni blok."""
    out: list[str] = []
    for line in lines:
        mark, text = (line[0], line[1:]) if line[0] in "\x01\x02\x04" else ("", line)
        prev = out[-1] if out else ""
        fresh = (mark in ("\x01", "\x02") or not prev or prev.startswith("## ") or _MADDE.match(text) or re.match(r"EK ?[-–]? ?\d+$", text) or _MARK.match(text)
                 or _BOLUM.match(text) or _BOLUM.match(prev) or prev.endswith((".", ":", ";", "?", "!"))
                 or (mark == "\x04" and (prev.endswith(",") or not text[:1].islower())))
        if fresh or prev.startswith("| "):
            out.append({"\x01": "## ", "\x02": "| "}.get(mark, "") + text)
        else:
            out[-1] = f"{prev} {text}"
    return out


def pdf_lines(data: bytes, columns: bool = False) -> list[str]:
    def text(*opts: str) -> str:
        return subprocess.run(["pdftotext", "-layout", *opts, "-", "-"], input=data, capture_output=True, check=True).stdout.decode()

    if not columns:
        return clean_pages(text())
    info = subprocess.run(["pdfinfo", "-l", "9", "-"], input=data, capture_output=True, check=True).stdout.decode("utf-8", "replace")
    w, h = max((int(float(a)), int(float(b))) for a, b in re.findall(r"size:\s+([\d.]+) x ([\d.]+)", info))
    left, right = (text("-x", str(x), "-y", "0", "-W", str(w // 2), "-H", str(h)).split("\f") for x in (0, w // 2))
    return clean_pages("\f".join(x for pair in zip(left, right) for x in pair))


_PAGE_NO = re.compile(r"^(?:sayfa\s*)?[-–]?\s*\d{1,3}\s*(?:/\s*\d{1,3})?\s*[-–]?$|^sayfa \d.*$", re.I)


_BLANK = re.compile(r"\.{8,}|…{3,}|_{6,}|(?:\. ){6,}")  # doldurulacak form satırları ve içindekiler


def clean_pages(raw: str) -> list[str]:
    """Sayfa numaralarını ve her sayfada yinelenen üst/alt bilgi satırlarını atar."""
    pages = [[t for x in p.split("\n") if (t := _sp(x)) and not _BLANK.search(t)] for p in raw.split("\f")]
    pages = [p for p in pages if p]
    edge = Counter(x for p in pages for x in {*p[:2], *p[-2:]})
    often = {x for x, n in edge.items() if n > 2 and n >= len(pages) / 2 and not _MADDE.match(x)}
    out = []
    for p in pages:
        n = len(p)
        out += [x for i, x in enumerate(p) if not (i < 2 or i >= n - 2) or not (_PAGE_NO.match(x) or x in often)]
    return out


def ocr_lines(name: str, data: bytes) -> list[str]:
    """Taranmış (metin katmanı olmayan) PDF: 300 dpi, eğrilik düzeltme, tesseract Türkçe."""
    ham = Path(os.environ.get("ITU_HAM", "")) / f"{name}.ocr.txt"
    if ham.exists():
        raw = ham.read_text(encoding="utf-8")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["pdftoppm", "-r", "300", "-gray", "-png", "-", f"{tmp}/p"], input=data, check=True)
            pages = []
            for png in sorted(Path(tmp).glob("*.png")):
                subprocess.run(["convert", png, "-background", "white", "-deskew", "40%", "+repage", png], check=True)
                pages.append(subprocess.run(["tesseract", png, "-", "-l", "tur", "--psm", "4"], capture_output=True, check=True).stdout.decode())
            raw = "\f".join(pages)
    return [t for x in clean_pages(raw) if (t := ocr_fix(x))]


def ocr_fix(line: str) -> str:
    """Tesseract'ın bu belgelerdeki düzenli hataları: "%25" → "9625", "MADDE | -" → "MADDE 1 -", çerçeve çizgisi kalıntıları."""
    line = re.sub(r"(?<![\d.,/])(?:9[06o]|[“”]0?)(?=(?:100|[1-9]\d|[05]0)(?:[.,]\d+)?(?![\d/]))(?! ?sayılı)", "%", line) if re.search(
        r"burslu|oran|ücret|not|indirim|sınıf|üye|staj|artış|İngilizce|['’]", line) else line
    line = re.sub(r"^(\W*(?:GEÇİCİ )?madde) *[|lIİ] *(?=[-–—(])", r"\1 1 ", line, flags=re.I)
    line = re.sub(r"^\W*[oe] +(?=madde ?\d)", "", line, flags=re.I)
    line = re.sub(r"^\(?0\) ", "(1) ", line).strip("|_~ ")
    return line if len(re.findall(r"[^\W\d_]", line)) > 1 or re.search(r"\d", line) else ""


def sss_lines(html: str) -> list[str]:
    """Enstitü SSS sayfası soruları sayfaya gömülü veri olarak taşır."""
    i = html.index("const data = ") + 13
    data = json.loads(re.sub(r",(\s*[\]}])", r"\1", html[i: html.index("};", i) + 1]))
    out = []
    for key, items in data.items():
        out.append(f"## {SSS_ADLARI.get(key, key)}")
        for q in items:
            out += [f"Soru: {_sp(q['question'])}", "Cevap: " + _sp(q["answer"].replace("/n", " "))]
    return out


def to_text(name: str, data: bytes) -> str:
    tur, url, title = DOCS[name]
    extra = EXTRA.get(name, {})
    if data[:4] == b"%PDF":
        lines = ocr_lines(name, data) if extra.get("ocr") else pdf_lines(data, extra.get("sutun", False))
        for old, new in extra.get("duzelt", []):  # görüntüyle karşılaştırılarak elle düzeltilen OCR hataları
            fixed = [new if x == old[1:] else x for x in lines] if old[0] == "^" else [x.replace(old, new) for x in lines]
            if fixed == lines:
                raise ValueError(f"{name}: düzeltilecek metin yok: {old}")
            lines = [x for x in fixed if x]
        if end := extra.get("kes"):  # belgenin sonundaki boş formlar
            lines = lines[:next(i for i, x in enumerate(lines) if end in x)]
        lines = unwrap(mark_numbered(lines) if extra.get("bolme") == "numara" else lines)
        if (cut := next((i for i, x in enumerate(lines) if tur == "yok" and re.match(r"_{5}|Yönetmeliğin Yayımlandığı", x)), 0)):
            lines = lines[:cut]  # değişiklik tablosu ve dipnotlar
        lines[0] = re.sub(r"^Üniversite Senatosu: [\d./]+ .*? Yönerge (?=Amaç)", "", lines[0])
        if name == "rehber-basvuru-sss":
            body = " ".join(lines)
            lines = [_sp(x) for x in re.split(r"(?=\bSoru : |\bCevap : )", body)]
            lines = [re.sub(r"^(Soru|Cevap) : ", r"\1: ", x) for x in lines if x]
    elif name == "rehber-lisansustu-sss":
        lines = sss_lines(data.decode("utf-8", "replace"))
    elif name in EXTRA:
        lines = unwrap(html_lines(data.decode("utf-8", "replace"), "body"))
        lines = lines[next(i for i, x in enumerate(lines) if title in x):]
    else:
        lines = unwrap(html_lines(data.decode("utf-8", "replace"), ".content-area" if tur == "esas" else ".sfContentBlock"))
    head = " ".join(lines[:8])
    tarih, sayi = re.search(r"\b(\d{1,2}\.\d{1,2}\.\d{4})\b", head), re.search(r"Sayı\s*:\s*(\d+)", head)
    meta = [f"BAŞLIK: {title}", f"TÜR: {tur}", f"KAYNAK: {url}", f"ERİŞİM: {date.today():%d.%m.%Y}"]
    if extra.get("senato"):
        meta.append(f"SENATO: {extra['senato']}")
    elif name not in EXTRA and tur == "esas" and tarih and sayi:
        meta.append(f"SENATO: {tarih[1]} / {sayi[1]}")
    drop, kept = [s for d, s, _ in STALE if d == name], []
    skip = False
    for line in lines:
        if any(s in line for s in drop):
            skip = line.startswith("Soru:")
            continue
        if skip and line.startswith("Cevap:"):
            skip = False
            continue
        kept.append(line)
    if name in GROUPS:
        names, grouped = iter(GROUPS[name]), []
        for line in kept:
            if line.startswith("## 1. "):
                grouped.append(f"## {next(names)}")
            grouped.append(line.removeprefix("## "))
        kept = grouped
    return "\n".join([*meta, "=" * 20, *kept]) + "\n"


# ── ayrıştırma ─────────────────────────────────────────────────────────────

def _is_heading(line: str) -> bool:
    return len(line) <= 90 and not line.startswith(("| ", "Tablo ")) and not _MARK.match(line) and not line.endswith((".", ";", ":", ",", "!", "?", '"', "”"))


_DUZEY = ("Yüksek lisans", "Doktora", "II. öğretim tezsiz programlar")


def guide_levels(lines: list[str]) -> list[str]:
    """Rehber sayfasında tek satırlık düzey başlığı altındaki cümlelere yazılır: "Doktora" + "Belgeyi …" → "Doktora: Belgeyi …"
    (yoksa yalnızca doktora için olan kural yüksek lisansın sanılıyor). Sayfa sonundaki menü atılır."""
    out: list[str] = []
    level, menu = "", False
    for x in lines:
        menu = not x.startswith("## ") and (menu or x == "Hızlı bağlantılar")
        if menu or x == "TOEFL iBT":  # TOEFL başlığının içeriği STALE ile çıktı
            continue
        if x in _DUZEY:
            level = x
            continue
        if len(x) < 40 and not x.endswith((".", ":")):
            level = ""
        out.append(f"{level}: {x}" if level and not x.startswith("## ") else x)
    return out


def parse(name: str, text: str) -> dict:
    head, body = text.split("=" * 20 + "\n", 1)
    meta = dict(x.split(": ", 1) for x in head.strip().split("\n"))
    lines = [x for x in body.split("\n") if x.strip()]
    if name == "rehber-lisansustu-basvuru":
        lines = guide_levels(lines)
    if mode := EXTRA.get(name, {}).get("bolme"):
        return finish(name, meta, sections(lines, mode))
    bolumler = [{"sira": 1, "baslik": "", "altBaslik": "", "maddeler": []}]
    cur: dict | None = None
    has_madde = sum(bool(_MADDE.match(x)) for x in lines) >= 3
    title_key = re.sub(r"\W", "", meta["BAŞLIK"]).lower()
    section = 0

    def new(no, baslik: str, gecici: bool = False, etiket: str | None = None) -> dict:
        m = {"no": no, "gecici": gecici, "baslik": baslik, "fikralar": [], "atiflar": []}
        if etiket:
            m["etiket"] = etiket
        bolumler[-1]["maddeler"].append(m)
        return m

    def heading_before(i: int) -> str:
        """Maddenin hemen önündeki başlık satırı (önceki maddenin metnine katılmaz)."""
        return lines[i - 1].removeprefix("## ") if i and _is_heading(lines[i - 1].removeprefix("## ")) and not _BOLUM.match(lines[i - 1]) else ""

    if has_madde:
        starts = [i for i, x in enumerate(lines) if _MADDE.match(x)]
        if name in EXTRA:  # içindekiler sayfasından ya da antetten gelen, 1. maddeden önceki satırlar madde değildir
            starts = starts[next((k for k, i in enumerate(starts) if _MADDE.match(lines[i])["no"] == "1"), 0):]
        part, last = "", 0  # aynı belgede ikinci kez 1. maddeden başlayan kısım (ör. yönerge + uygulama esasları)
        for k, i in enumerate(starts):
            m = _MADDE.match(lines[i])
            end = starts[k + 1] if k + 1 < len(starts) else len(lines)
            # Maddenin sonundaki bölüm adı ve sonraki maddenin başlığı bu maddenin metni değildir
            block = lines[i + 1: end]
            if k + 1 < len(starts):
                for j, x in enumerate(block):
                    if _BOLUM.match(x):
                        block = block[:j]
                        break
                else:
                    while block and heading_before(i + 1 + len(block)) and len(block[-1]) <= 90:
                        block.pop()
            before = lines[starts[k - 1] + 1 if k else 0: i]
            for j, x in enumerate(before):
                if _BOLUM.match(x):
                    alt = [y for y in before[j + 1:] if _is_heading(y)]
                    if bolumler[-1]["maddeler"] or bolumler[-1]["baslik"]:
                        bolumler.append({"sira": len(bolumler) + 1, "baslik": "", "altBaslik": "", "maddeler": []})
                    bolumler[-1].update(baslik=x.strip("() "), altBaslik=alt[0].strip("() ") if alt else "")
            baslik = _sp(_AMEND.sub("", heading_before(i))) if i else ""
            if re.sub(r"\W", "", baslik).lower() in title_key or baslik.startswith("Madde"):
                baslik = ""  # belgenin kendi adı
            alt = bolumler[-1]["altBaslik"]
            if baslik and alt and baslik == alt and not bolumler[-1]["maddeler"] and re.search(r",| ve ", baslik):
                baslik = ""  # "Amaç, Kapsam ve Dayanak": bölümün adı, maddenin değil
            rest = m["rest"].strip()
            bare = _AMEND.sub("", rest).strip()
            if block and not baslik and bare and _is_heading(bare) and not block[0].startswith("| "):  # "MADDE 2- Kapsam" + ayrı satırda metin
                baslik, rest = bare, "".join(_AMEND.findall(rest)).strip()
            gecici = bool(m["g"]) or name in EXPIRED
            no = int(m["no"])
            if name in EXTRA and not gecici and no == 1 and last > 1:
                part = next((x for x in reversed(lines[starts[k - 1]: i]) if re.search(r"ESASLARI|YÖNERGESİ|Hususlar$", x)), "İkinci kısım")
                part = part.split("ÜNİVERSİTESİ ")[-1].title().replace("I", "ı").replace("i̇", "i") if part.isupper() else part
            last = last if gecici else no
            texts = [x for x in [rest, *block] if x]
            ekler: list[list[str]] = []
            if name in EXTRA and k + 1 == len(starts) or (k + 1 < len(starts) and part == "" and re.search("yürütür|yürütülür", " ".join(texts[:2]))):
                cut = next((j for j, x in enumerate(texts) if j and re.match(r"(?-i:EK|Ek)(?:LER)?\b[ :–-]", x + " ")), None)
                if cut:
                    for x in texts[cut:]:
                        if re.match(r"(?-i:EK|Ek)(?:LER)?\b[ :–-]", x + " ") or not ekler:
                            ekler.append([])
                        ekler[-1].append(x)
                    texts = texts[:cut]
            cur = new(f"2-{no}" if part and not gecici else no, baslik, gecici, f"{part}, Madde {no}" if part and not gecici else None)
            cur["fikralar"] = [{"no": n, "metin": x.removeprefix("| ").removeprefix("## "), "bentler": []} for n, x in enumerate(texts, 1)]
            for n, ek in enumerate(ekler, 1):
                if len(" ".join(ek)) > 60 and not EXTRA.get(name, {}).get("eksiz"):
                    e = new(f"ek{n}", ek[0][:90], False, f"Ek {n}")
                    e["fikralar"] = [{"no": j, "metin": x.removeprefix("| ").removeprefix("## "), "bentler": []} for j, x in enumerate(ek, 1)]
    else:
        def title_line(x: str) -> bool:
            key = re.sub(r"\W", "", x).lower()
            return len(key) > 8 and (key in title_key or title_key in key) and len(key) < 1.5 * len(title_key)
        while lines and (title_line(lines[0]) or re.match(r"^(\d{1,2}\.\d{1,2}\.\d{4}|Üniversite Senatosu|Sayı|İSTANBUL TEKNİK ÜNİVERSİTESİ$)", lines[0], re.I)):
            lines.pop(0)
        split = re.compile(r"^## (?P<a>.+)$" if any(x.startswith("## ") for x in lines) else
                           r"^(?P<a>[A-E][-)]\s?.+|[1-9]\. (?:Lisans|Uluslararası).+Puanlar\w*)$")
        if name in EXPIRED:
            split = re.compile(r"^(?P<a>\d{1,2})\) ")
        for x in lines:
            m = None if name in WHOLE else split.match(x)
            if m or cur is None:
                section += 1
                label = m["a"].strip(" :") if m and name not in EXPIRED else ""
                cur = new(f"b{section}", label, name in EXPIRED,
                          "Esaslar" if name in WHOLE else f"{section}. bölüm" if not label or tur_esas(meta) else f"“{label}” bölümü")
                if m and name not in EXPIRED:
                    continue
            cur["fikralar"].append({"no": len(cur["fikralar"]) + 1, "metin": x.removeprefix("| "), "bentler": []})
        bolumler[-1]["maddeler"] = [m for m in bolumler[-1]["maddeler"] if m["fikralar"]]
    return finish(name, meta, bolumler)


_NUM = re.compile(r"^(?P<no>\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+(?P<a>\S.*)$")


def sections(lines: list[str], mode: str) -> list[dict]:
    """Maddesiz belgeler. "numara": "4.3 İhtiyaç Bursu" gibi numaralı başlıklar; "bap": "Proje Adı (KISALTMA): …"."""
    tops: dict[str, str] = {}
    out: list[dict] = []
    bolum = ust = ""

    def new(no: str, baslik: str, etiket: str) -> None:
        out.append({"no": no, "gecici": False, "baslik": baslik, "fikralar": [], "atiflar": [], "etiket": etiket})

    def add(text: str) -> None:
        if text := text.strip():
            if not out:
                new("b0", "", "Giriş")
            out[-1]["fikralar"].append({"no": len(out[-1]["fikralar"]) + 1, "metin": text, "bentler": []})

    for i, raw in enumerate(lines):
        x = raw.removeprefix("## ").removeprefix("| ")
        if mode == "baslik":
            if m := re.match(r"^\(\d+\) (?P<a>[A-ZÇĞİÖŞÜ][^:.]{4,60}):$", x):
                new(f"b{len(out) + 1}", m["a"], f"“{m['a']}” bölümü")
                continue
        elif mode == "numara":
            m, md = _NUM.match(x) if raw.startswith("## ") else None, _MADDE.match(x)
            if m:
                tops[m["no"]] = m["a"]
                ust = tops.get(m["no"].rsplit(".", 1)[0], "") if "." in m["no"] else ""
                new(m["no"], m["a"] + (f" ({ust.rstrip('.')})" if ust and ust != m["a"] else ""), f"{m['no']}. bölüm")
                continue
            if md:
                bas = lines[i - 1] if _is_heading(lines[i - 1]) and out and len(out[-1]["fikralar"]) > 1 else ""
                if bas:
                    out[-1]["fikralar"].pop()
                new(f"m{md['no']}", bas, f"Madde {md['no']}")
                x = md["rest"]
        elif _BOLUM.match(x) or (m := re.match(r"^((?:[A-ZÇĞİÖŞÜ]+) BÖLÜM)\b\s*(.*)$", x)):
            bolum = x
            continue
        elif "TANIM" not in bolum and (m := re.match(r"^(?:\d{1,2}\. )?(?P<a>[A-ZÇĞİÖŞÜ][^:.]{3,130}):\s*(?P<rest>.*)$", x)):
            words = [w for w in re.findall(r"[^\W\d_]{3,}", m["a"]) if w not in {"için", "ile", "veya"}]
            if out and out[-1]["baslik"].endswith("Destek Limitleri") and re.search(r"Proje|\(", m["a"]):
                pass  # "Genel Araştırma Projesi (GAP): 400.000 TL" listesi tek bölümde kalır
            elif words and sum(w[0].isupper() for w in words) >= 0.8 * len(words) and m["a"] != "Açıklama":
                if not m["a"].endswith("İlkeleri"):
                    ust = m["a"]
                new(f"b{len(out) + 1}", m["a"] if m["a"] == ust else f"{m['a']} ({ust})", f"“{m['a']}” bölümü")
                x = m["rest"]
        add(x)
    return [{"sira": 1, "baslik": "", "altBaslik": "", "maddeler": [m for m in out if m["fikralar"]]}]


def finish(name: str, meta: dict, bolumler: list[dict]) -> dict:
    from parse_mevzuat import atif_cikart
    bolumler = [b for b in bolumler if b["maddeler"]]
    for b in bolumler:
        for m in b["maddeler"]:
            m["atiflar"] = atif_cikart("\n".join(f["metin"] for f in m["fikralar"]), m["no"])
    return {"meta": {"mevzuatNo": name, "tur": meta["TÜR"], "baslik": meta["BAŞLIK"], "kaynak": meta["KAYNAK"],
                     "senato": meta.get("SENATO", ""), "erisim": meta["ERİŞİM"]},
            "bolumler": bolumler, "atiflar": [a for b in bolumler for m in b["maddeler"] for a in m["atiflar"]]}


def tur_esas(meta: dict) -> bool:
    return meta["TÜR"] == "esas"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", action="store_true")
    ap.add_argument("--belge", nargs="+", default=list(DOCS), choices=list(DOCS), metavar="AD", help="yalnızca bu belgeler")
    args = ap.parse_args()
    TXT.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    if args.indir:
        with ThreadPoolExecutor(4) as ex:
            for name, data in zip(args.belge, ex.map(fetch, args.belge)):
                (TXT / f"{name}.txt").write_text(to_text(name, data), encoding="utf-8")
    for name in args.belge:
        d = parse(name, (TXT / f"{name}.txt").read_text(encoding="utf-8"))
        (OUT / f"{name}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        ms = [m for b in d["bolumler"] for m in b["maddeler"]]
        print(f"{name:32} {len(ms):3} madde, {sum(m['gecici'] for m in ms)} geçici, senato {d['meta']['senato'] or '-'}")


if __name__ == "__main__":
    main()
