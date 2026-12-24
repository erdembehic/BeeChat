# BeeChat — İTÜ Mevzuat Asistanı

İTÜ yönetmelikleri ve atıf yapılan kanunlar üzerinde çapraz referanslı RAG.

**Ne nerede çalışır**

| Parça | Nerede | Model |
|---|---|---|
| Embedding (maddeler bir kez, sorular her seferinde) | sunucu içinde, CPU, API'siz | `intfloat/multilingual-e5-base` |
| Rerank | sunucu içinde, CPU, API'siz | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Konu dışı koruması (1. katman) | sunucu içinde, embedding benzerliği | `rag/topic.py` |
| Vektör veritabanı | `./qdrant_data` (dosya) veya Qdrant sunucusu | — |
| Yanıt üreten LLM | **ücretsiz mod:** sunucunun NVIDIA anahtarı · **kendi sağlayıcım:** kullanıcının anahtarı | varsayılan `nvidia/nemotron-3.5-super-vl-120b-a12b`, yedek `nvidia/nemotron-3-ultra-550b-a55b` |

```
tarayıcı ─► API ─► kural kapısı ─► yerel konu sınıflandırıcısı ─(kararsızsa)─► LLM sınıflandırıcı
                                        │
                                        └─► yerel embedding ─► Qdrant + BM25 (+ çapraz atıf) ─► yerel rerank ─► LLM
```

Mevzuat değişince yalnızca indeks yeniden kurulur (`python -m rag.run_index --recreate`).

## Hızlı başlangıç (tek komut, Docker gerekmez)

Python 3.11+ gerekir. **Windows:** `BeeChat.bat` dosyasına çift tıklayın · **macOS/Linux:** `./beechat.sh`.
İkisi de sanal ortamı kurar ve uygulamayı açar. Elle:

```bash
pip install -r requirements.txt     # torch'un CPU sürümü dahil (~1 GB disk)
python start.py                     # ilk seferde modelleri indirir ve indeksi kurar, sonra tarayıcıyı açar
```

Sunum paketi (kod + kurulu indeks, tek zip): `python tools/package.py` → `dist/`.

- **İlk indeks kurulumu tek seferliktir:** 4 çekirdekli CPU'da ~20-30 dk. Kurulmuş `qdrant_data/` klasörü
  (~130 MB) başka makinelere kopyalanabilir; aynı modelle kurulduğu sürece yeniden kurmaya gerek yoktur.
- `.env` içinde `NVIDIA_API_KEY` varsa **ücretsiz mod** açılır (IP başına günde `FREE_RATE_PER_DAY`=30 soru).
  Yoksa kullanıcılar sayfadaki **Ayarlar**'dan kendi sağlayıcılarının adresini, anahtarını ve modelini girer.
- Anahtarsız deneme: `python start.py --demo` (arayüzü göstermek için basit taklit modeller).
- Aynı ağdaki cihazlardan erişim: `HOST=0.0.0.0 python start.py`.

## Kullanıcının kendi model sağlayıcısı

- Anahtar yalnızca tarayıcıda tutulur (varsayılan: sekme kapanınca silinir); her istekte sunucudan geçip
  sağlayıcıya iletilir, sunucuda saklanmaz ve günlüğe yazılmaz.
- Sunucu yalnızca `USER_LLM_HOSTS` listesindeki sağlayıcılara HTTPS ile bağlanır (iç ağa istek atılamaz).
- Kullanıcı modelinin yanıtları ve sınıflandırma kararları paylaşılan önbelleğe yazılmaz.
- Koruma katmanları ve hız sınırları her iki modda da geçerlidir.

## Doğruluk ve kalibrasyon (ölçülmüş)

```bash
python tools/eval_retrieval.py -v                          # 29 altın soru (eval/gold.jsonl)
python tools/eval_retrieval.py --gold eval/prova.json      # prova soruları
python tools/eval_retrieval.py --gold eval/holdout.jsonl   # ayar yapılırken kullanılmayan 25 soru
python tools/prova.py                                      # çalışan uygulamaya sorar, yanıtları raporlar (PROVA.md)
python tools/calibrate_guard.py                            # konu içi/dışı ayrımı
```

Getirme: vektör + kelime araması (BM25) → 20 aday → rerank → maddenin tamamı (yerel modeller, 4 CPU):

| Set | Soru | İlk sırada doğru | İlk 3 | İlk 6 (LLM'e giden) | MRR | süre (p50) |
|---|---|---|---|---|---|---|
| Altın | 29 | %93 | %100 | %100 | 0,97 | 0,88 sn |
| Prova | 22 | %82 | %95 | %100 | 0,90 | 0,82 sn |
| **Bağımsız (holdout)** | 25 | **%88** | **%96** | **%100** | **0,92** | 0,91 sn |

Durum analizi sorularında LLM'in çıkardığı ek sorgular olmadan, yalnızca ham metinle ölçüldü.
Ölçülen, doğru maddenin bulunmasıdır; LLM'in yanıt doğruluğu ayrıca elle denetlenmelidir (`tools/prova.py`).

Konu sınıflandırıcısı (örnek cümlelerden bağımsız 30 soru): yanlış ret 0/16, kaçan konu dışı 0/14,
3 kararsız (LLM'e kalır). Reranker skoru tek başına ayıramıyor (günlük dille yazılmış öğrenci soruları
kek tarifinden düşük puan alıyor), bu yüzden alaka eşiği (`RELEVANCE_MIN`) varsayılan olarak kapalıdır.
Takip mesajları (önceki soru konu içiyken 28 + 28 kısa mesaj): yanlış ret 0/28, kaçan 0/28, 20'si LLM'siz
engellendi, kalanı LLM sınıflandırıcısına kaldı.

Uyarı: Soru setleri küçüktür. Altın ve prova soruları ayar yapılırken kullanıldı, holdout kullanılmadı;
yeni ayar yaparken holdout'a bakmayın. Gerçek öğrenci sorularıyla genişletilmeli.

## Kurulum (Docker, ~100 kullanıcı)

```bash
cp .env.example .env     # NVIDIA_API_KEY gir; diğer üç gizli anahtarı `openssl rand -hex 32` ile üret
docker compose up -d qdrant
docker compose run --rm api python -m rag.run_index    # bir kez; ~10 bin madde
docker compose up -d                                   # Open WebUI → http://localhost:3000
```

Alan adıyla HTTPS: `.env` içine `DOMAIN=...` ve `WEBUI_BIND=127.0.0.1` yazıp `docker compose --profile https up -d`.
Öneri: 4 vCPU / 8 GB RAM. API yük altında ~4 GB bellek kullanır (dosya modunda ölçüldü). Bir sorgunun yerel kısmı (koruma + embedding + rerank) 4 CPU'da ~0,7 sn sürer ve CPU'yu meşgul
eder; dakikada ~55 yeni soru üst sınırdır (100 eşzamanlı istekle, sahte LLM'le ölçüldü; fazlası "yoğun" yanıtı alır) (önbellekten dönenler hariç). Daha fazlası için GPU'lu sunucu
veya ayrı bir embedding/rerank servisi (ör. Hugging Face TEI) gerekir.

## Yerel geliştirme

```bash
pip install -r requirements-dev.txt
docker run -d -p 6333:6333 qdrant/qdrant
export QDRANT_URL=http://localhost:6333 ALLOW_NO_AUTH=1   # NVIDIA_API_KEY yalnızca LLM için
python -m rag.run_index && python -m rag.run_query "Doktora azami öğrenim süresi nedir?"
uvicorn api.main:app --port 8000          # API
pip install -r requirements-chainlit.txt && chainlit run app.py   # isteğe bağlı geliştirme arayüzü (auth yok)
pytest && ruff check .
```

## Güvenlik ve konu dışı koruması

- API `API_KEYS` olmadan açılmaz; Open WebUI ile yalnızca compose ağında konuşur, dışarıya port açılmaz.
- Kullanıcı başına dakika/gün sınırı (`X-OpenWebUI-User-Id`), global eşzamanlılık sınırı ve sınırlı kuyruk;
  NVIDIA'ya giden toplam istek `NVIDIA_RPM` ile sınırlanır.
- Mesaj sırası: kural kapısı (boş/uzun/injection/selamlama) → önbellek → yerel konu sınıflandırıcısı
  (açıkça konu dışıysa engeller, açıkça konu içiyse geçirir) → kararsızsa LLM sınıflandırıcı
  (mevzuat / konu dışı / manipülasyon) → erişim → üretim. Konu dışı isteklerde sabit yanıt döner,
  yanıt üretilmez. Kaynaklar `<kaynak>` etiketleriyle veri olarak verilir.
- Ücretsiz modda IP başına günlük kota; kendi sağlayıcısını kullananlar için yalnızca dakika/gün sınırı.
- İçerik günlüğe yazılmaz; yalnızca kullanıcı özeti (hash), mod, sonuç ve süre.
- Konu sınıflandırıcısının örnekleri `rag/topic.py` içindedir; eşik `TOPIC_MIN` / `TOPIC_MARGIN`.
  Değişiklikten sonra `python tools/calibrate_guard.py` ile yanlış ret / kaçan konu dışı sayısını kontrol edin.

## Veri kontrolü

```bash
python tools/check_data.py                       # LLM'siz: ID, boyut, sızıntı, atıf çözümü, madde boşlukları
python tools/validate_llm.py --list-models       # NVIDIA'daki Qwen modelleri
python tools/validate_llm.py --model <id> --dry-run   # token ve süre tahmini
python tools/validate_llm.py --model <id>        # madde bazlı atomik denetim → reports/llm_validation.jsonl
```

---

## Bilgi katmanı: kurallar, öğrenci soruları ve bağlar (`bilgi/`)

Mevzuat değişince elle kural yazılmaz; katman belgelerden yeniden üretilir (1104 madde, 5810 kural, 4923 öğrenci sorusu,
531 maddeler arası bağ):

```bash
python tools/build_knowledge.py                 # yalnızca metni değişen maddeler yeniden işlenir
python tools/build_knowledge.py --belge 22644   # tek belge
python -m rag.run_index                         # yeni öğrenci sorularını indekse ekler
```

- **Kural:** koşul → sonuç → istisna → aynen alıntı. Alıntısı maddede geçmeyen ya da metinde olmayan sayı içeren kural atılır.
- **Bağ:** "21 inci madde" gibi atıflar metinden kesin kuralla çıkarılır; istisna, sonraki aşama ve tanım bağlarını model
  önerir, metinde kanıtı (atıf ya da nadir ortak kavram) olmayanı elenir. Yanıta giren her zaman maddenin kendi cümlesidir.
- **Öğrenci soruları** maddeyi aday yapar, sıralamayı değiştirmez. **Kapsam** (`kapsam.json`) hangi belgenin hangi programa
  ait olduğunu belgenin adı, kapsamı ve sorularından türetir.
- Elle yazılmış tek liste `rag/jargon.py`: öğrenci sözü → resmî terim ("harç" → katkı payı). Kural içermez, yalnızca aramada
  kullanılır.

## Veri kaynağı: İTÜ yönetmelikleri

Kaynak: [mevzuat.gov.tr](https://www.mevzuat.gov.tr)
İndirme tarihi: 23.09.2026
Toplam: 57 yönetmelik

## Liste

| No | Ad | RG Tarihi |
|----|-----|-----------|
| 45139 | İSTANBUL TEKNİK ÜNİVERSİTESİ MADEN OPTİMİZASYON VE PLANLAMA
 UYGULAMA VE ARAŞTIR | 12.05.2026 |
| 42634 | İSTANBUL TEKNİK ÜNİVERSİTESİ ÖN LİSANS/LİSANS İNGİLİZCE
 HAZIRLIK PROGRAMI EĞİTİ | 05.10.2025 |
| 42633 | İSTANBUL TEKNİK ÜNİVERSİTESİ ÇİFT DİPLOMAYA YÖNELİK
 ULUSLARARASI ORTAK LİSANS İ | 05.10.2025 |
| 42512 | İSTANBUL TEKNİK ÜNİVERSİTESİ UZAY DESTEK SİSTEMLERİ UYGULAMA VE ARAŞTIRMA MERKEZ | 29.07.2025 |
| 42444 | İSTANBUL TEKNİK ÜNİVERSİTESİ YAZ ÖĞRETİMİ YÖNETMELİĞİ | 14.06.2025 |
| 41257 | İSTANBUL TEKNİK ÜNİVERSİTESİ BTS DİJİTAL İKİZ UYGULAMA VE
 ARAŞTIRMA MERKEZİ YÖN | 19.01.2025 |
| 40646 | İSTANBUL TEKNİK ÜNİVERSİTESİ TÜRKİYE İŞ BANKASI MARMARA AKTİF FAY TEHLİKE VE RİS | 21.01.2024 |
| 40469 | İSTANBUL TEKNİK ÜNİVERSİTESİ SİBER GÜVENLİK MESLEK YÜKSEKOKULU ÖN LİSANS EĞİTİM  | 04.12.2023 |
| 39797 | İSTANBUL TEKNİK ÜNİVERSİTESİ İTÜ-TUSAŞ HAVA ARAÇLARI MÜKEMMELİYET UYGULAMA VE AR | 30.10.2022 |
| 39371 | İSTANBUL TEKNİK ÜNİVERSİTESİ MEKATRONİK UYGULAMA
 VE ARAŞTIRMA MERKEZİ YÖNETMELİ | 12.02.2022 |
| 39066 | İSTANBUL TEKNİK ÜNİVERSİTESİ TÜRKÇE ÖĞRETİMİ UYGULAMA
 VE ARAŞTIRMA MERKEZİ YÖNE | 26.11.2021 |
| 39026 | İSTANBUL TEKNİK ÜNİVERSİTESİ İLERİ ARAÇ TEKNOLOJİLERİ
 UYGULAMA VE ARAŞTIRMA MER | 29.10.2021 |
| 38936 | İSTANBUL TEKNİK ÜNİVERSİTESİ DÖNER SERMAYE İŞLETMESİ YÖNETMELİĞİ | 17.09.2021 |
| 38771 | İSTANBUL TEKNİK ÜNİVERSİTESİ DENİZCİLİK EĞİTİMİ
 UYGULAMA VE ARAŞTIRMA MERKEZİ Y | 04.07.2021 |
| 38426 | İSTANBUL TEKNİK ÜNİVERSİTESİ DEMİRYOLU ULAŞIMI EMNİYETİ VE
 GÜVENLİĞİ UYGULAMA V | 22.03.2021 |
| 34882 | İSTANBUL TEKNİK ÜNİVERSİTESİ SİBER GÜVENLİK, KUANTUM
 HESAPLAMA VE VERİ BİLİMİ U | 26.09.2020 |
| 34310 | İSTANBUL TEKNİK ÜNİVERSİTESİ DENİZCİLİK TEÇHİZATI TEST
 UYGULAMA VE ARAŞTIRMA ME | 26.02.2020 |
| 34036 | İSTANBUL TEKNİK ÜNİVERSİTESİ HAVACILIK
 ENSTİTÜSÜ YÖNETMELİĞİ | 16.12.2019 |
| 33855 | İSTANBUL TEKNİK ÜNİVERSİTESİ KRİTİK VE FONKSİYONEL
 MALZEME TEKNOLOJİLERİ UYGULA | 08.10.2019 |
| 33825 | İSTANBUL TEKNİK ÜNİVERSİTESİ TIBBİ CİHAZLAR UYGULAMA
 VE ARAŞTIRMA MERKEZİ YÖNET | 29.09.2019 |
| 31538 | İSTANBUL TEKNİK ÜNİVERSİTESİ NANOTEKNOLOJİ UYGULAMA
 VE ARAŞTIRMA MERKEZİ (ITUna | 22.05.2019 |
| 31520 | İSTANBUL TEKNİK ÜNİVERSİTESİ İKLİM DEĞİŞİKLİĞİ UYGULAMA VE ARAŞTIRMA MERKEZİ YÖN | 17.05.2019 |
| 31444 | İSTANBUL TEKNİK ÜNİVERSİTESİ SOSYAL İNOVASYON
 UYGULAMA VE ARAŞTIRMA MERKEZİ YÖN | 21.04.2019 |
| 31281 | İSTANBUL TEKNİK ÜNİVERSİTESİ TÜRK BOĞAZLARI DENİZCİLİK
 UYGULAMA VE ARAŞTIRMA ME | 25.02.2019 |
| 29023 | İSTANBUL TEKNİK ÜNİVERSİTESİ YAPAY ZEKA VE VERİ BİLİMİ UYGULAMA VEARAŞTIRMA MERK | 02.12.2018 |
| 28941 | İSTANBUL TEKNİK ÜNİVERSİTESİ DOĞU AKDENİZOŞİNOGRAFİ VE LİMNOLOJİ UYGULAMA VE ARA | 06.11.2018 |
| 24531 | İSTANBUL TEKNİK ÜNİVERSİTESİ İSTANBUL REGÜLASYON UYGULAMA VE ARAŞTIRMA MERKEZİ Y | 24.04.2018 |
| 24445 | İSTANBUL TEKNİK ÜNİVERSİTESİ ÇİFT DİPLOMAYA YÖNELİK
 ULUSLARARASI ORTAK LİSANS P | 07.03.2018 |
| 23852 | İSTANBUL TEKNİK ÜNİVERSİTESİ HAVACILIK VE UZAY TEKNOLOJİLERİ UYGULAMA VE ARAŞTIR | 15.08.2017 |
| 23368 | İSTANBUL TEKNİK ÜNİVERSİTESİ LİSANSÜSTÜ EĞİTİM VE
 ÖĞRETİM YÖNETMELİĞİ | 25.02.2017 |
| 22644 | İSTANBUL TEKNİK ÜNİVERSİTESİ LİSANS
 EĞİTİM VE ÖĞRETİM YÖNETMELİĞİ | 11.07.2016 |
| 20458 | İSTANBUL TEKNİK ÜNİVERSİTESİ KUTUP ARAŞTIRMALARI UYGULAMA VE ARAŞTIRMA MERKEZİ Y | 17.01.2015 |
| 19711 | İSTANBUL TEKNİK ÜNİVERSİTESİ PROF. DR. DİNCER TOPACIK ULUSAL MEMBRAN TEKNOLOJİLE | 26.05.2014 |
| 19141 | İSTANBUL TEKNİK ÜNİVERSİTESİ GİRİŞİMCİLİK,İNOVASYON VE YÖNETİM UYGULAMA VE ARAŞT | 19.12.2013 |
| 17218 | İSTANBUL TEKNİK ÜNİVERSİTESİ DENİZCİLİK FAKÜLTESİ LİSANS EĞİTİM VE ÖĞRETİM YÖNET | 20.03.2013 |
| 16397 | İSTANBUL TEKNİK ÜNİVERSİTESİ ULUSAL COĞRAFİ BİLGİ TEKNOLOJİLERİ İNOVASYON UYGULA | 19.07.2012 |
| 16333 | İSTANBUL TEKNİK ÜNİVERSİTESİ ELEKTRONİK TASARIM VE METROLOJİ UYGULAMA VE ARAŞTIR | 05.07.2012 |
| 15923 | İSTANBUL TEKNİK ÜNİVERSİTESİ MARDİN UYGULAMA VE ARAŞTIRMA MERKEZİ YÖNETMELİĞİ | 29.02.2012 |
| 15900 | İSTANBUL TEKNİK ÜNİVERSİTESİ TÜRK MUSİKİSİ DEVLET KONSERVATUARI LİSANS EĞİTİM VE | 19.02.2012 |
| 15846 | İSTANBUL TEKNİK ÜNİVERSİTESİ ÖNLİSANS EĞİTİM VE ÖĞRETİM YÖNETMELİĞİ | 29.01.2012 |
| 14866 | İSTANBUL TEKNİK ÜNİVERSİTESİ TARIM VE ÇEVRE BİLİŞİMİ UYGULAMA VE ARAŞTIRMA MERKE | 01.04.2011 |
| 14675 | İSTANBUL TEKNİK ÜNİVERSİTESİ KONUT ARAŞTIRMA UYGULAMA VE ARAŞTIRMA MERKEZİ YÖNET | 17.01.2011 |
| 14546 | İSTANBUL TEKNİK ÜNİVERSİTESİ ULUSAL YÜKSEK BAŞARIMLI HESAPLAMA UYGULAMA VE ARAŞT | 27.12.2010 |
| 14347 | İSTANBUL TEKNİK ÜNİVERSİTESİ DEPREM MÜHENDİSLİĞİ VE AFET YÖNETİMİ ENSTİTÜSÜ YÖNE | 06.10.2010 |
| 13921 | İSTANBUL TEKNİK ÜNİVERSİTESİ UYDU HABERLEŞME VE UZAKTAN ALGILAMA UYGULAMA VE ARA | 12.04.2010 |
| 13688 | İSTANBUL TEKNİK ÜNİVERSİTESİ BİLİM-TOPLUM UYGULAMA VE ARAŞTIRMA MERKEZİ YÖNETMEL | 03.01.2010 |
| 13621 | İSTANBUL TEKNİK ÜNİVERSİTESİ BİLİM, MÜHENDİSLİK VE TEKNOLOJİDE KADIN ARAŞTIRMALA | 17.12.2009 |
| 12496 | İSTANBUL TEKNİK ÜNİVERSİTESİ AFET YÖNETİM ARAŞTIRMA VE UYGULAMA MERKEZİ YÖNETMEL | 03.10.2008 |
| 11011 | İSTANBUL TEKNİK ÜNİVERSİTESİ PROFESÖR DOKTOR EMİN TURAN ONAT MALZEMELERİN DİNAMİ | 14.01.2007 |
| 8036 | İSTANBUL TEKNİK ÜNİVERSİTESİ TÜRK MUSİKİSİ DEVLET KONSERVATUARI ÇALGI  BÖLÜMÜ HA | 27.03.2005 |
| 10335 | İSTANBUL TEKNİK ÜNİVERSİTESİ BİLİŞİM ENSTİTÜSÜ YÖNETMELİĞİ | 13.07.1999 |
| 10336 | İSTANBUL TEKNİK ÜNİVERSİTESİ DENİZCİLİK FAKÜLTESİ LİSANS İNGİLİZCE GELİŞTİRME EĞ | 07.11.1997 |
| 10338 | İSTANBUL TEKNİK ÜNİVERSİTESİ AVRASYA YERBİLİMLERİ ENSTİTÜSÜ YÖNETMELİĞİ | 01.02.1997 |
| 10339 | İSTANBUL TEKNİK ÜNİVERSİTESİ SÜREKLİ EĞİTİM MERKEZİ (SEM) YÖNETMELİĞİ | 04.02.1996 |
| 10075 | İSTANBUL TEKNİK ÜNİVERSİTESİ AYDINLATMA TÜRK MİLLİ KOMİTESİ YÖNETMELİĞİ | 31.10.1995 |
| 7164 | İSTANBUL TEKNİK ÜNİVERSİTESİ
 DİPLOMA, DİPLOMA DEFTERİ, MEZUNİYET BELGESİ İLE
 D | 03.09.1993 |
| 7162 | İSTANBUL TEKNİK ÜNİVERSİTESİ
 İSTANBUL ARAŞTIRMA MERKEZİ YÖNETMELİĞİ | 29.07.1992 |

## Veri kaynağı: Senato esasları, yönergeler ve enstitü rehberleri (`parsed_itu/`)

Yönetmelikler birçok konuyu "Senato tarafından belirlenir" diyerek Senato esaslarına bırakır: başvuru koşulları, dil belgesi,
not sistemi, izin, yatay geçiş. Kaynak: [ÖİDB mevzuat sayfası](https://www.sis.itu.edu.tr/TR/mevzuat/mevzuat.php) ve
[Lisansüstü Eğitim Enstitüsü](https://lee.itu.edu.tr). Erişim tarihi: 24.12.2026

```bash
python parse_itu.py            # itu/*.txt → parsed_itu/*.json
python parse_itu.py --indir    # sayfaları yeniden indirir (bs4, lxml gerekir)
python -m rag.run_index
```

Rehberler mevzuat değildir: model onlara "web rehberi" etiketiyle bakar, çelişkide Senato esası geçerlidir. Senato esasıyla
çelişen eski rehber yanıtları `parse_itu.py` içindeki `STALE` listesiyle dışarıda bırakılır.

| Belge | Tür | Senato kararı | Bölüm/madde |
|---|---|---|---|
| [İTÜ Lisansüstü Eğitim Ve Öğretim Yönetmeliği Senato Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/lisansustu-esaslar.php) | Senato esası/yönerge | 05.01.2017 / 645 | 74 |
| [İTÜ Geçerli İngilizce Sınavlar Ve Minimum Puanları](https://www.sis.itu.edu.tr/TR/mevzuat/ingilizce-gecerli-sinavlar.php) | Senato esası/yönerge | 08.07.2021 / 776 | 4 |
| [İTÜ Bütünleşik Yüksek Lisans (masterbee) Programı Uygulama Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/masterBee-butunlesik-program-esaslari.php) | Senato esası/yönerge | 30.10.2025 / 895 | 25 |
| [İTÜ Doktora Tezlerinin Bilimsel Yayınlardan Hazırlanmasına İlişkin Yönerge](https://lee.itu.edu.tr/docs/librariesprovider66/mevzuatlar/yonergeler/doktora-tezlerinin-bilimsel-yayinlardan-hazirlanmasi.pdf) | Senato esası/yönerge | – | 1 |
| [İTÜ Ders Başarı Ölçme Ve Değerlendirme Senato Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/ders-basari-olcme-ve-degerlendirme-senato-esaslari.php) | Senato esası/yönerge | 28.09.2023 / 845 | 11 |
| [İTÜ Sınav Uygulama Yönergesi](https://www.sis.itu.edu.tr/TR/mevzuat/sinav-uygulama-yonerge.php) | Senato esası/yönerge | 04.02.2026 / 904 | 16 |
| [İTÜ Mazeretlerin Kabulü Ve Mazeret Sınavlarının Yapılış Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/mazeret-sinav-esaslar.php) | Senato esası/yönerge | – | 11 |
| [İTÜ Azami Öğretim Süresini Tamamlamasına Rağmen Mezun Olamayan Lisans Son Sınıf Öğrencileri İçin Yapılacak İşlemlere İlişkin Esaslar](https://www.sis.itu.edu.tr/TR/mevzuat/lisans-mezun-olamayan-esaslar.php) | Senato esası/yönerge | 29.04.2021 / 770 | 3 |
| [İTÜ Lisans Programları Yatay Geçiş, Çift Anadal Programı (çap) Ve Yandal Programı Yönergesi](https://www.sis.itu.edu.tr/TR/mevzuat/yatay-cap-yandal-yonerge.php) | Senato esası/yönerge | 07.08.2025 / 888 | 35 |
| [İTÜ Muafiyet Ve İntibak İşlemleri Yönergesi](https://www.sis.itu.edu.tr/TR/mevzuat/muafiyet-intibak-yonerge.php) | Senato esası/yönerge | 26.05.2017 / 653 | 13 |
| [İTÜ Muafiyet Ve İntibak İşlemleri Not Dönüşüm Tablosu](https://www.sis.itu.edu.tr/TR/mevzuat/muafiyet-intibak-not-donusum-tablo.php) | Senato esası/yönerge | 26.05.2017 / 653 | 1 |
| [İTÜ Beklemeli Öğrenciler İçin 2. Yıl İngilizce Hazırlık Programı Uygulama Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/beklemeli-hazirlik-esaslar.php) | Senato esası/yönerge | 19.06.2025 / 884 | 1 |
| [İTÜ Staj Genel Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/staj-genel-esaslar.php) | Senato esası/yönerge | 28.04.2022 / 802 | 49 |
| [İTÜ Mezuniyet Tarihlerinden Sonra Stajını Tamamlayan Öğrencilerin Mezuniyetleri İle İlgili Koşullar](https://www.sis.itu.edu.tr/TR/mevzuat/mezuniyet-staj-kosullar.php) | Senato esası/yönerge | 08.08.2017 / 657 | 1 |
| [İTÜ Tasarım Projesi / Diploma Projesi Alınması, Teslimi Ve Sınavı Hakkında Senato Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/bitirme-esaslar.php) | Senato esası/yönerge | 26.06.2019 / 705 | 15 |
| [İTÜ Ders Planı Dışı Faaliyet Kaydı (mikrokredi) Uygulama Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/ders-plani-disi-faaliyet-kaydi-uygulama-esaslari.php) | Senato esası/yönerge | 19.11.2026 / 926 | 29 |
| [İTÜ Uzaktan Eğitim İçin Uygulama Esas Ve Usulleri](https://www.sis.itu.edu.tr/TR/mevzuat/uzaktan-egitim-uygulama-esaslar.php) | Senato esası/yönerge | 05.12.2019 / 137 | 17 |
| [İTÜ Özel Öğrenci Yönergesi](https://www.sis.itu.edu.tr/TR/mevzuat/ozel-ogrenci-yonerge.php) | Senato esası/yönerge | 26.05.2017 / 653 | 15 |
| [İTÜ Erasmus+ Lisans Değişim Programı Senato Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/erasmus-degisim-program-esaslar.php) | Senato esası/yönerge | – | 14 |
| [İTÜ Önlisans Ve Lisans Mezunları Derece Belirleme Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/lisans-mezun-derece-esaslar.php) | Senato esası/yönerge | 15.06.2017 / 654 | 1 |
| [İTÜ Diploma, Diploma Defteri, Sertifika İle Diğer Belgelerin Düzenlenmesine İlişkin Yönerge](https://www.sis.itu.edu.tr/TR/mevzuat/diploma-yonerge.php) | Senato esası/yönerge | 20.04.2017 / 650 | 19 |
| [İTÜ Lisans Eğitimi Öğrenci Danışmanlığına İlişkin Esaslar](https://www.sis.itu.edu.tr/TR/mevzuat/ogrenci-danisman-esaslar.php) | Senato esası/yönerge | 20.7.2000 / 303 | 12 |
| [İTÜ Öğrenci Dekanlığı Yönergesi](https://www.sis.itu.edu.tr/TR/mevzuat/ogrenci-dekanligi-yonerge.php) | Senato esası/yönerge | 30.07.2026 / 918 | 23 |
| [İTÜ Öğrenci Konseyi Yönergesi](https://www.sis.itu.edu.tr/TR/mevzuat/ogrenci-konsey-yonerge.pdf) | Senato esası/yönerge | 03.12.2021 / 790 | 39 |
| [İTÜ Akademik Onur Sözü Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/akademik-onur-sozu-esaslar.php) | Senato esası/yönerge | 1.12.2010 / 526 | 6 |
| [İTÜ Lisans Programlarına Yurt Dışından Öğrenci Kabulüne İlişkin Başvuru Ve Kayıt-kabul Yönergesi](https://www.sis.itu.edu.tr/TR/mevzuat/lisans-yurtdisi-ogrenci-kabul-yonerge.php) | Senato esası/yönerge | 06.04.2023 / 830 | 17 |
| [İTÜ 7592 Sayılı Af Kanunu Senato Uygulama Esasları](https://www.sis.itu.edu.tr/TR/mevzuat/7592-af-senato-esaslari.pdf) | Senato esası/yönerge | – | 28 |
| [İTÜ Lisansüstü Eğitim Enstitüsü rehberi: Lisansüstü başvuru](https://lee.itu.edu.tr/adayogrenciler/lisansustu-basvuru) | enstitü rehberi | – | 6 |
| [İTÜ Lisansüstü Eğitim Enstitüsü rehberi: Lisansüstü yatay geçiş](https://lee.itu.edu.tr/adayogrenciler/yatay-gecis) | enstitü rehberi | – | 1 |
| [İTÜ Lisansüstü Eğitim Enstitüsü rehberi: Yüksek lisans süreci](https://lee.itu.edu.tr/ogrenciler/yuksek-lisans) | enstitü rehberi | – | 3 |
| [İTÜ Lisansüstü Eğitim Enstitüsü rehberi: Doktora süreci](https://lee.itu.edu.tr/ogrenciler/doktora/doktora-surecler) | enstitü rehberi | – | 4 |
| [İTÜ Lisansüstü Eğitim Enstitüsü: Lisansüstü sık sorulan sorular](https://lee.itu.edu.tr/sss) | enstitü rehberi | – | 13 |
| [İTÜ Öğrenci İşleri: Lisansüstü başvuruları sıkça sorulan sorular](https://www.sis.itu.edu.tr/onkayitlar/lisansustu/SSS.pdf) | enstitü rehberi | – | 1 |
