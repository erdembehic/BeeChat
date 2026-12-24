"""LLM bağlamı: kaynakları veri olarak etiketler (prompt injection'a karşı sınırlı)."""
from __future__ import annotations

import re

from .knowledge import knowledge
from .models import RetrievedChunk

MAX_CONTEXT_CHARS = 32000
_CITE = re.compile(r"\[(\d{1,2}(?:\s*[,;]\s*\d{1,2})*)\]")


def _etiket(meta: dict) -> str:
    return meta.get("maddeEtiket") or f"Madde {meta.get('maddeNo', '?')}"


def source_label(rc: RetrievedChunk) -> str:
    m = rc.chunk.metadata
    return f"{m['baslik']} — {_etiket(m)}"


def unique_sources(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen: set[str] = set()
    out: list[RetrievedChunk] = []
    for rc in chunks:
        label = source_label(rc)
        if label not in seen:
            seen.add(label)
            out.append(rc)
    return out


def _numbers(chunks: list[RetrievedChunk]) -> dict[str, int]:
    """Madde → kaynak numarası. Aynı maddenin parçaları aynı numarayı taşır."""
    return {source_label(rc): i for i, rc in enumerate(unique_sources(chunks), 1)}


# Durum analizi: önce öğrencinin girdiği durum, sonra karar; sonucun ilk cümlesi kararla çelişmesin
ANALYSIS_NOTES = """Önce <notlar> ve </notlar> arasında, en fazla 90 kelimeyle kendine not al (öğrenci görmez): öğrencinin verdiği her \
sayıyı ve sınıfı, kaynaklarda bunlara bağlanan eşiklerle tek tek karşılaştır; bu yüzden girdiği özel durumu ve o durumun kuralını \
[no]'suyla yaz; özel durumun kuralı genel kuralın önüne geçer. "En çok N yarıyıl/yıl" denen süre, N'incisi bitince \
dolmuştur, ondan önce dolmamıştır; hangisi olduğunu yaz. Kararını yaz: evet, hayır, "şu şartla evet" ya da "yazmıyor". \
Sonra bu duruma uygulanan bendin alıntılanan cümlelerindeki hakları sırayla say: ilk hak, sonraki süre, en son kalan için tanınan \
hak. Ardından </notlar> yazıp başlıklarla yanıtı ver; öğrenciye "siz" diye yaz. Sonuç'un ilk cümlesi bu kararı düz cümleyle \
anlatsın ("Karar:" yazma; soru "ne olur" ise evet/hayır deme, sonucu yaz), genel kural olmasın. Haklarınız bölümünde yalnızca \
bu duruma ait haklar olsun ve hiçbiri eksik kalmasın: alıntılardaki "… hakkından yararlanır", "… hakkı tanınır/verilir" diye biten \
her cümle, koşuluyla birlikte ayrı bir maddedir. Aynı hükmü iki kez yazma."""


def _escape(text: str) -> str:
    return text.replace("</kaynak", "‹/kaynak").replace("</soru", "‹/soru")


_HEAD = re.compile(r"^\s*([a-zçğıöşü])\) ([^:\n]{3,160}):.*şunlardır:\s*$")
_ITEM = re.compile(r"^\s*(\d+)\) (?!\(İptal)(.+?)[,.]?\s*$")
_BENT = re.compile(r"^\s*[a-zçğıöşü]\) ")


def label_items(text: str) -> str:
    """"c) Bir yarıyıl uzaklaştırma: … şunlardır: 1) … 5) Kopya çekmek" listelerinde her fiilin yanına sonucunu
    yazar. Model uzun ceza listesinde fiili başlığıyla eşleştiremiyor (yanlış bent, "hüküm yok" yanıtı)."""
    out, harf, head = [], "", ""
    for line in text.split("\n"):
        if m := _HEAD.match(line):
            harf, head = m[1], m[2]
        elif _BENT.match(line):
            head = ""
        elif head and (m := _ITEM.match(line)):
            line = f"{m[1]}) {m[2]} → {head} ({harf}-{m[1]})"
        out.append(line)
    return "\n".join(out)


def build_context(chunks: list[RetrievedChunk], max_chars: int = MAX_CONTEXT_CHARS) -> str:
    parts: list[str] = []
    total = 0
    nos = _numbers(chunks)
    for rc in chunks:
        m = rc.chunk.metadata
        xref = ' atif="çapraz referans"' if rc.source == "ref_expansion" else ""
        belge = m["baslik"].replace('"', "'")
        konu = (m.get("maddeBaslik") or "").replace('"', "'")
        konu = f' baslik="{konu}"' if konu else ""
        konu += {"rehber": ' tur="web rehberi"', "yok": ' tur="YÖK çerçeve yönetmeliği"'}.get(m.get("tur"), "")
        if group := knowledge().groups.get(str(m.get("mevzuatNo", ""))):
            konu += f' yalnizca="{group.replace(chr(34), chr(39))}"'
        block = (
            f'<kaynak no="{nos[source_label(rc)]}" belge="{belge}" madde="{_etiket(m)}"{konu}{xref}>\n'
            f"{_escape(label_items(rc.chunk.content))}\n</kaynak>"
        )
        if parts and total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


# Uzun kaynaktan sonra gelen hatırlatmaya model, sistem mesajındaki aynı kuraldan çok daha iyi uyuyor.
REMINDER = """Yanıtlarken:
- Soruyu bir öğrenci soruyor. Personele, memura veya başka mesleklere ait hüküm ve süreleri yazma.
- Soruda program adı geçmiyorsa yalnızca lisans yönetmeliğindeki (yoksa genel hükümdeki) kuralı yaz; diğer programların \
sayılarını yazma.
- Lisans yönetmeliğindeki kuralı yüksek lisans veya doktora sorusunun yanıtı olarak verme.
- yalnizca="…" yazan kaynak yalnızca o grubun belgesidir. Öğrenci o gruptan olduğunu söylemediyse yanıtı bu işareti \
taşımayan kaynaktan ver; böyle bir kaynak yoksa kuralın hangi grup için olduğunu açıkça yaz.
- tur="web rehberi" olan kaynak bilgi sayfasıdır: yönetmelik veya Senato esası başka bir şey söylüyorsa onu yaz. \
Kural hem esasta hem rehberde varsa esası kaynak göster; rehberi başvuru adımları ve belgeler için kullan.
- tur="YÖK çerçeve yönetmeliği" olan kaynak bütün üniversiteler için alt sınırı koyar: aynı konuda İTÜ yönetmeliği veya \
Senato esası varsa yanıtı ondan ver.
- İki kaynak aynı durum için farklı sayı veya sonuç yazıyorsa birini seçme, aralarında kaynakta yazmayan bir ayrım da \
uydurma: ikisini de kaynağıyla yaz ve ilgili birime sorulmasını öner.
- Bir kaynakta "Yüksek lisans:" veya "Doktora:" ile başlayan satır yalnızca o düzey içindir.
- Olumlu ve olumsuz fiilleri karıştırma (ödemek / ödememek, girmek / girmemek).
- Aynı fiil veya durum bir maddenin birden çok bendinde farklı sonuca bağlanmışsa hepsini yaz; süreç aşamalıysa bütün \
aşamaları koşullarıyla yaz.
- "Hayır", "olmaz" demeden önce aynı maddenin devamına bak. Madde hem genel bir sınır koyup hem de daha fazlasını isteyenler \
için şart arıyorsa, şartı sağlayan sınırı aşabilir: yanıt "hayır" değil, "şu şartı sağlarsanız evet"tir. Böyle \
durumda söze evet/hayır ile değil, şartın kendisiyle başla.
- Bir hükmü yalnızca kendi koşulu için kullan. "A'yı sağlamayan X olur" hükmü, B'yi yapmayanın X olacağı anlamına gelmez. \
Ama soru günlük dille \
sorulur: hükmün resmî ifadesi aynı şeyi anlatıyorsa hüküm uygulanır, kelimenin aynen geçmesi gerekmez. Sorulan durumun sonucu yazmıyorsa "kaynaklarda açıkça yazmıyor" de, sonra en yakın ilgili hakkı anlat.
- Sorulan şart, sınav veya hak kaynaklarda hiç geçmiyorsa "yoktur" deme; "kaynaklarda bu konuda bilgi yok" de."""


NOTES = """Önce <notlar> ve </notlar> arasında, en fazla 70 kelimeyle kendine not al (öğrenci görmez): soruyu aynen yaz; soruya uygulanan \
hükümler ve [no]'ları; sınırı aşmaya izin veren şart veya istisnalar; sorulan durumun sonucu kaynakta açıkça yazıyor mu, \
yoksa benzer görünen hüküm başka bir koşul için mi. Evet/hayır sorusuysa kararını yaz: evet, hayır, "şu şartla evet" \
ya da "yazmıyor" (şartı sağlayana izin varsa hayır değil, şartla evettir). Sonra </notlar> yazıp bu karara uygun yanıtı ver; her \
paragrafın ve maddenin sonuna dayandığı hükmü "(Belge adı, Madde X) [no]" biçiminde ekle."""

def build_user_message(soru: str, chunks: list[RetrievedChunk]) -> str:
    from .hints import build_hints
    return f"<kaynaklar>\n{build_context(chunks)}\n</kaynaklar>\n\n<soru>\n{_escape(soru)}\n</soru>{build_hints(soru, chunks)}\n\n{REMINDER}\n\n{NOTES}"


_OFFICIAL = re.compile(r"https://(www\.mevzuat\.gov\.tr|(\w+\.)*itu\.edu\.tr)/")


def _url(meta: dict) -> str:
    url = meta.get("kaynak") or ""
    return url if _OFFICIAL.match(url) else ""


def _cited(text: str) -> set[int]:
    """Yanıttaki [1], [2, 3] biçimli atıf numaraları."""
    return {int(n) for grp in _CITE.findall(text) for n in re.findall(r"\d+", grp)}


def source_items(chunks: list[RetrievedChunk], limit: int = 6, answer: str = "") -> list[dict]:
    """Kullanıcıya gösterilecek kaynaklar; "no" bağlamdaki (ve yanıttaki) numarayla aynıdır.
    Yanıt numarayla atıf yapıyorsa yalnızca o maddeler, yapmıyorsa doğrudan bulunan ilk `limit` madde."""
    nos = _numbers(chunks)
    unique = unique_sources(chunks)
    cited = _cited(answer)
    picked = [rc for rc in unique if nos[source_label(rc)] in cited]
    is_cited = bool(picked)
    texts: dict[str, str] = {}  # maddenin aynen metni: okuyan yanıtı kaynağından doğrulayabilsin
    for rc in chunks:
        label = source_label(rc)
        texts[label] = "\n".join(x for x in (texts.get(label), rc.chunk.content.strip()) if x)
    if not picked:
        picked = [rc for rc in unique if rc.source == "dense"][:limit]
    out = []
    for rc in picked:
        m = rc.chunk.metadata
        out.append({"no": nos[source_label(rc)], "belge": m["baslik"], "madde": _etiket(m), "url": _url(m),
                    "atif": is_cited, "metin": texts[source_label(rc)],
                    "bagli": knowledge().related(m.get("parent_id", rc.chunk.id))})
    return out


def footer_from_items(items: list[dict]) -> str:
    if not items:
        return ""
    lines = []
    for it in items:
        label = f"{it['belge']} — {it['madde']}"
        link = f"[{label}]({it['url']})" if it.get("url") else label
        lines.append(f"- **{it['no']}.** {link}")
    return "\n\n---\n**Kaynaklar:**\n" + "\n".join(lines)


def sources_footer(chunks: list[RetrievedChunk], limit: int = 6) -> str:
    return footer_from_items(source_items(chunks, limit))
