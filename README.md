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
python tools/eval_retrieval.py --gold eval/holdout.jsonl   # ayrı tutulan 25 kontrol sorusu
python tools/prova.py                                      # çalışan uygulamaya sorar, yanıtları raporlar (PROVA.md)
python tools/calibrate_guard.py                            # konu içi/dışı ayrımı
```

Getirme: vektör + kelime araması (BM25) → 20 aday → rerank → maddenin tamamı (yerel modeller, 4 CPU):

| Set | Soru | İlk sırada doğru | İlk 3 | İlk 6 (LLM'e giden) | MRR |
|---|---|---|---|---|---|
| Altın | 29 | %90 | %100 | %100 | 0,94 |
| Günlük dil | 18 | %89 | %94 | %94 | 0,92 |
| Lisansüstü | 40 | %68 | %85 | %98 | 0,78 |
| Kampüs yaşamı (yurt, burs, kütüphane …) | 24 | %67 | %100 | %100 | 0,83 |
| Prova | 22 | %64 | %91 | %95 | 0,78 |
| **Ayrı tutulan (holdout)** | 25 | **%80** | **%96** | **%100** | **0,89** |
| **Toplam** | 158 | **%75** | | **%98** | |

Durum analizi sorularında LLM'in çıkardığı ek sorgular olmadan, yalnızca ham metinle ölçüldü.
Ölçülen, doğru maddenin bulunmasıdır; LLM'in yanıt doğruluğu ayrıca elle denetlenmelidir (`tools/prova.py`).

Konu sınıflandırıcısı (örnek cümlelerden bağımsız 30 soru): yanlış ret 0/16, kaçan konu dışı 0/14,
3 kararsız (LLM'e kalır). Reranker skoru tek başına ayıramıyor (günlük dille yazılmış öğrenci soruları
kek tarifinden düşük puan alıyor), bu yüzden alaka eşiği (`RELEVANCE_MIN`) varsayılan olarak kapalıdır.
Takip mesajları (önceki soru konu içiyken 28 + 28 kısa mesaj): yanlış ret 0/28, kaçan 0/28, 20'si LLM'siz
engellendi, kalanı LLM sınıflandırıcısına kaldı.

Uyarı: Soru setleri küçüktür. Holdout dışındaki setler ayar yapılırken kullanıldı; holdout yalnızca
kontrol için izlendi, yeni ayar yaparken ona göre seçim yapmayın. Gerçek öğrenci sorularıyla genişletilmeli.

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

Mevzuat değişince elle kural yazılmaz; katman belgelerden yeniden üretilir (2301 madde, 13516 kural, 13800 kadar öğrenci sorusu,
2315 maddeler arası bağ):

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
not sistemi, izin, yatay geçiş. Yurt, burs, kulüp, kütüphane, engelsiz eğitim ve kampüs yaşamı da yönergelerle düzenlenir.
Kaynak: [ÖİDB mevzuat sayfası](https://www.sis.itu.edu.tr/TR/mevzuat/mevzuat.php),
[Yazı İşleri yönergeler ve esaslar listesi](https://yaziisleri.itu.edu.tr/mevzuatlar/yonergeler-ve-esaslar-test),
[SKS yönergeleri](https://sks.itu.edu.tr/hakkimizda/yonergelerimiz), [Lisansüstü Eğitim Enstitüsü](https://lee.itu.edu.tr) ve
mevzuat.gov.tr. Erişim tarihi: 24.12.2026

```bash
python parse_itu.py            # itu/*.txt → parsed_itu/*.json
python parse_itu.py --indir    # yeniden indirir (bs4, lxml, poppler-utils; taranmış belgeler için imagemagick, tesseract-ocr-tur)
python -m rag.run_index
```

Rehberler mevzuat değildir: model onlara "web rehberi" etiketiyle bakar, çelişkide Senato esası geçerlidir. Senato esasıyla
çelişen eski rehber yanıtları `parse_itu.py` içindeki `STALE` listesiyle dışarıda bırakılır.
YÖK çerçeve yönetmelikleri bütün üniversiteler için alt sınırdır; aynı konuda İTÜ metni varsa o öne geçer. Belge listesi
`itu/belgeler.json` dosyasındadır: `ocr` taranmış belgeyi, `atlanan` resmî metnin kendisinde bulunmayan madde numarasını,
`idari` yalnızca personeli ve yönetimi ilgilendiren belgeyi gösterir. Yürürlükten kalkan ya da yerine yenisi çıkan metinler
(ör. 694 sayılı Ar-Ge Yönetimi Yönergesi, 900 sayılı mikrokredi esasları, 7143 ve 7417 af esasları) alınmaz.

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
| [İTÜ Burs Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/it%C3%BC-burs-y%C3%B6nergesib100339be2084a7491eaeb2915aae0e1.pdf?sfvrsn=e0e01da0_0) | Senato esası/yönerge | 20.03.2025 / 877 | 23 |
| [İTÜ Öğrenci Yurtları Yönergesi](https://sks.itu.edu.tr/docs/librariesprovider99/yonergeler/ogrenci-yurtlari-yonergesi.pdf?sfvrsn=26332169_18) | Senato esası/yönerge | – | 30 |
| [İTÜ Yurt Süreçlerini Geliştirme Komisyonu Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-yurt-s%C3%BCre%C3%A7lerini-geli%C5%9Ftirme-komisyonu-y%C3%B6nergesi---912a45deb217a2246079ecda9b6f2240c97.pdf?sfvrsn=1b91d5e1_0) | Senato esası/yönerge | 15.05.2026 / 912 | 14 |
| [İTÜ Yılmaz Akdoruk Öğrenci Konukevi Yönergesi](https://sks.itu.edu.tr/docs/librariesprovider99/yonergeler/konukevi-yonergesi.pdf?sfvrsn=f20a9dc4_6) | Senato esası/yönerge | 06.06.2024 / 860 | 20 |
| [İTÜ Öğrenci Kulüpleri Ve Öğrenci Faaliyetleri Koordinatörlüğü Yönergesi](https://sks.itu.edu.tr/docs/librariesprovider99/yonergeler/ogrenci-koordinatorlugu-yonergesi.pdf?sfvrsn=10b0123e_6) | Senato esası/yönerge | – | 46 |
| [İTÜ Proje Takımları Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-proje-tak%C4%B1mlar%C4%B1-y%C3%B6nergesi---804.pdf?sfvrsn=680f0d26_0) (taranmış, OCR) | Senato esası/yönerge | 31.05.2022 / 804 | 25 |
| [İTÜ Özel Gereksinimli Öğrenciler İçin Eğitimde Fırsat Eşitliği Yönergesi](https://sks.itu.edu.tr/docs/librariesprovider99/yonergeler/egitimde-firsat-esitligi-yonergesi.pdf?sfvrsn=f20af93d_6) | Senato esası/yönerge | 21.01.2021 / 759 | 17 |
| [İTÜ Engelli Öğrenci Birimi Yönergesi](https://sks.itu.edu.tr/docs/librariesprovider99/yonergeler/engelli-birimi-yonergesi.pdf?sfvrsn=ba1ffc8_8) | Senato esası/yönerge | 27.05.2019 / 703 | 15 |
| [İTÜ Kütüphane Ve Dokümantasyon Daire Başkanlığı Yönergesi Ve Yararlanma Koşulları](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-k%C3%BCt%C3%BCphane-ve-dok%C3%BCmantasyon-daire-ba%C5%9Fkanl%C4%B1%C4%9F%C4%B1-y%C3%B6nergesi-ve-yararlanma-ko%C5%9Fullar%C4%B1---871.pdf?sfvrsn=91862f35_0) | Senato esası/yönerge | 19.12.2024 / 871 | 49 |
| [İTÜ Akademik Açık Arşiv Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-akademik-a%C3%A7%C4%B1k-ar%C5%9Fiv-y%C3%B6nergesi---900.pdf?sfvrsn=2024c761_0) | Senato esası/yönerge | 26.12.2025 / 900 | 14 |
| [İTÜ Yemek Hizmetleri Öğrenci Denetim Komisyonu Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-yemek-hizmetleri-%C3%B6%C4%9Frenci-denetim-komisyonu-y%C3%B6nergesi---882.pdf?sfvrsn=439556d2_0) | Senato esası/yönerge | 22.05.2025 / 882 | 14 |
| [İTÜ Sağlık Hizmetleri Şube Müdürlüğü Yönergesi](https://sks.itu.edu.tr/docs/librariesprovider99/yonergeler/saglik-mudurlugu-yonergesi.pdf?sfvrsn=17f743b8_6) | Senato esası/yönerge | 06.07.2023 / 838 | 19 |
| [İTÜ Spor Tesisleri İşletme Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-spor-tesisleri-i%C5%9Fletme-y%C3%B6nergesi---649.pdf?sfvrsn=8e62717a_0) (taranmış, OCR) | Senato esası/yönerge | 06.04.2017 / 649 | 20 |
| [İTÜ Kampüs Hayvanları Yönergesi](https://sks.itu.edu.tr/docs/librariesprovider99/yonergeler/kampus-hayvanlari-yonergesi6d6b54adf40f41c493b9aa90bde2b6b3.pdf?sfvrsn=1a9d9b07_6) | Senato esası/yönerge | 17.04.2025 / 879 | 18 |
| [İTÜ Ayazağa Ve Şehir Kampüsleri Araç Geçiş İşlemleri Esasları](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-ayaza%C4%9Fa-ve-%C5%9Fehir-kamp%C3%BCsleri-ara%C3%A7-ge%C3%A7i%C5%9F-i%C5%9Flemleri-esaslar%C4%B1---849.pdf?sfvrsn=64236cc9_0) | Senato esası/yönerge | 17.11.2023 / 849 | 9 |
| [İTÜ Koruma Ve Güvenlik Müdürlüğü Trafik Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-koruma-ve-g%C3%BCvenlik-m%C3%BCd%C3%BCrl%C3%BC%C4%9F%C3%BC-trafik-y%C3%B6nergesi6d3cb1718c6d4d4fab6302d282096e41.pdf?sfvrsn=85484464_0) | Senato esası/yönerge | 27.11.2026 / 927 | 15 |
| [İTÜ Koruma Ve Güvenlik Müdürlüğü Koruma Ve Güvenlik Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-koruma-ve-g%C3%BCvenlik-m%C3%BCd%C3%BCrl%C3%BC%C4%9F%C3%BC-koruma-ve-g%C3%BCvenlik-y%C3%B6nergesi---847.pdf?sfvrsn=c6ed2c14_0) | Senato esası/yönerge | 27.10.2023 / 847 | 44 |
| [İTÜ Dumansız Hava Sahası Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-dumans%C4%B1z-hava-sahas%C4%B1-y%C3%B6nergesi---783.pdf?sfvrsn=275d42b0_0) (taranmış, OCR) | Senato esası/yönerge | 16.09.2021 / 783 | 20 |
| [İTÜ Sosyal Medya Kullanımı Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-sosyal-medya-kullan%C4%B1m%C4%B1-y%C3%B6nergesi---731.pdf?sfvrsn=d1406873_0) (taranmış, OCR) | Senato esası/yönerge | 21.04.2020 / 731 | 18 |
| [İTÜ Cinsel Taciz Ve Ayrımcılığı Önleme Yönergesi](https://www.sis.itu.edu.tr/YeniKayit202710/CINSEL_TACIZ.pdf) | Senato esası/yönerge | 11.09.2014 / 602 | 14 |
| [İTÜ Psikolojik Tacizle (mobbing) Mücadele, Değerlendirme Ve Önleme Kurulu Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-psikolojik-tacizle-%28mobb%C4%B1ng%29-m%C3%BCcadele-de%C4%9Ferlendirme-ve-%C3%B6nleme-kurulu-y%C3%B6nergesi---894-senato26e041faaf4b411b8fa9faa50d13ba27.pdf?sfvrsn=75330ca0_0) | Senato esası/yönerge | 15.10.2025 / 894 | 10 |
| [İTÜ Sınavlarda Uyulması Gereken Etik Hususlar](https://lee.itu.edu.tr/docs/librariesprovider66/mevzuatlar/yonergeler/s%c4%b1navlarda-uyulmas%c4%b1-gereken-etik-hususlar.pdf?sfvrsn=6c7d7143_4) | Senato esası/yönerge | – | 3 |
| [Yükseköğretim Kurumları Kısmi Zamanlı Öğrenci Çalıştırma Usul Ve Esasları](https://yarizamanli.itu.edu.tr/Esaslar.aspx) | Senato esası/yönerge | – | 14 |
| [İTÜ-KKTC Eğitim-araştırma Yerleşkeleri Kayıt Dondurma, Cezalı Kayıt Ve Kayıt Silme Esasları](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/it%C3%BC-kktc-e%C4%9Fitim-ara%C5%9Ft%C4%B1rma-yerle%C5%9Fkeleri-kay%C4%B1t-dondurma-cezal%C4%B1-kay%C4%B1t-ve-kay%C4%B1t-silme-esaslar%C4%B1---892-senato1e3d89d6cf274ede872f4215be9e4490.pdf?sfvrsn=34a1fa63_0) (taranmış, OCR) | Senato esası/yönerge | 26.09.2025 / 892 | 7 |
| [İTÜ-KKTC Yaz Öğretimi Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/it%C3%BC-kktc-yaz-%C3%B6%C4%9Fretimi-y%C3%B6nergesi---853.pdf?sfvrsn=ac19afab_0) (taranmış, OCR) | Senato esası/yönerge | 25.01.2024 / 853 | 19 |
| [İTÜ-KKTC Eğitim-araştırma Yerleşkeleri Burs Ve Yardım Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/it%C3%BC-kktc-e%C4%9Fitim-ara%C5%9Ft%C4%B1rma-yerle%C5%9Fkeleri-burs-ve-yard%C4%B1m-y%C3%B6nergesi---892-senato80f920decb234ba5b81b49cc75dda774.pdf?sfvrsn=b6701510_0) (taranmış, OCR) | Senato esası/yönerge | 26.09.2025 / 892 | 10 |
| [İTÜ-KKTC Lisans Programları Staj Esasları](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/evrakd8499fd99df14c85846c52c780b59cb6.pdf?sfvrsn=da5e8a81_0) (taranmış, OCR) | Senato esası/yönerge | 25.01.2024 / 853 | 49 |
| [İTÜ Bilimsel Araştırma Projeleri Uygulama Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-bilimsel-ara%C5%9Ft%C4%B1rma-projeleri-uygulama-y%C3%B6nergesi---855.pdf?sfvrsn=65b5ae33_0) | Senato esası/yönerge | 29.02.2024 / 855 | 39 |
| [İTÜ Bilimsel Araştırma Projeleri Koordinasyon Birimi Uygulama Esasları](https://bap.itu.edu.tr/docs/librariesprovider95/y%C3%B6nerge-ve-esaslar/e25-bap-uygulama-esaslar%C4%B1_15-09-2026.pdf?sfvrsn=ec0cffec_0) | Senato esası/yönerge | – | 59 |
| [İTÜ Lisansüstü En Başarılı Tez Ve Doktora Özel Ödülleri Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-lisans%C3%BCst%C3%BC-en-ba%C5%9Far%C4%B1l%C4%B1-tez-ve-doktora-%C3%B6zel-%C3%B6d%C3%BClleri-y%C3%B6nergesi---90661ecd1522a234e75a1dea05e21896255.pdf?sfvrsn=5bfc1432_0) | Senato esası/yönerge | 19.02.2026 / 906 | 14 |
| [İTÜ Ödül Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-%C3%B6d%C3%BCl-y%C3%B6nergesi---893-senatoa89934205199424f97d8158541095597.pdf?sfvrsn=ca67faa9_0) | Senato esası/yönerge | 06.10.2025 / 893 | 35 |
| [İTÜ Akademik Performans Ve Yayın Ödülleri Esasları](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-akademik-performans-ve-yay%C4%B1n-%C3%B6d%C3%BClleri-esaslar%C4%B1---909507519a75e8647cd9af0e72686b29449.pdf?sfvrsn=7a122262_0) | Senato esası/yönerge | 02.04.2026 / 909 | 14 |
| [İTÜ Akademik Yükseltme Ve Atama Ölçütleri İle İlgili Senato Esasları (2022)](https://pdb.itu.edu.tr/docs/librariesprovider175/default-document-library/itü-akademik-yükseltme-ve-atama-ölçütleri-ile-ilgili-senato-esasları-(2022)fdb06b4bceeb6433bf21ff0000f8c30d.pdf?sfvrsn=0) | Senato esası/yönerge | 04.11.2022 / 817 | 15 |
| [İTÜ Fikri Ve Sınai Mülkiyet Haklarına İlişkin İlke Ve Esaslar Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-fikri-ve-s%C4%B1nai-m%C3%BClkiyet-haklar%C4%B1na-ili%C5%9Fkin-ilke-ve-esaslar-y%C3%B6nergesi---860.pdf?sfvrsn=3a80d2c6_0) | Senato esası/yönerge | 06.06.2024 / 860 | 17 |
| [İTÜ Yayın Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-yay%C4%B1n-y%C3%B6nergesi---911f47479551bbb424d9d6d9fb8b0e1d71a.pdf?sfvrsn=830443be_0) (taranmış, OCR) | Senato esası/yönerge | 30.04.2026 / 911 | 23 |
| [İTÜ Araştırma Dekanlığı Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-ara%C5%9Ft%C4%B1rma-dekanl%C4%B1%C4%9F%C4%B1-y%C3%B6nergesi.pdf?sfvrsn=37c09247_0) | Senato esası/yönerge | 23.07.2026 / 917 | 21 |
| [İTÜ Sürdürülebilirlik Ofisi Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-s%C3%BCrd%C3%BCr%C3%BClebilirlik-ofisi-y%C3%B6nergesi.pdf?sfvrsn=c3427c68_0) | Senato esası/yönerge | 23.07.2026 / 917 | 17 |
| [İTÜ Kriz Sonrası Kentsel Yeniden İnşa Merkezi Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-kriz-sonras%C4%B1-kentsel-yeniden-in%C5%9Fa-merkezi-y%C3%B6nergesiad0209b49dcf444695f750924a171d08.pdf?sfvrsn=b869296c_0) | Senato esası/yönerge | 23.07.2026 / 917 | 18 |
| [İTÜ Merkezi Laboratuvar (itümer) Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-merkezi-laboratuvar-(it%C3%BCmer)-y%C3%B6nergesi---846.pdf?sfvrsn=74d95b67_0) | Senato esası/yönerge | 11.10.2023 / 846 | 17 |
| [İTÜ Laboratuvar Ve Uygulamalı Eğitim Çalışmalarında İş Sağlığı Ve Güvenliği Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-laboratuvar-ve-uygulamal%C4%B1-e%C4%9Fitim-%C3%A7al%C4%B1%C5%9Fmalar%C4%B1nda-i%C5%9F-sa%C4%9Fl%C4%B1%C4%9F%C4%B1-ve-g%C3%BCvenli%C4%9Fi-y%C3%B6nergesi---831.pdf?sfvrsn=47da5d68_0) (taranmış, OCR) | Senato esası/yönerge | 19.04.2023 / 831 | 27 |
| [İTÜ Uygulama Ve Araştırma Merkezleri Kurulma, İzleme Ve Değerlendirme Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-uygulama-ve-ara%C5%9Ft%C4%B1rma-merkezleri-kurulma-izleme-ve-de%C4%9Ferlendirme-y%C3%B6nergesi---78068c72da68a88428598f4e296e810d895.pdf?sfvrsn=8d5ff7fc_0) (taranmış, OCR) | Senato esası/yönerge | 26.08.2021 / 780 | 13 |
| [İTÜ Danışma Kurulları Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-dan%C4%B1%C5%9Fma-kurullar%C4%B1-y%C3%B6nergesi---9111f7d1a28c23b4046af4eed420a3b7162.pdf?sfvrsn=a728f30c_0) | Senato esası/yönerge | 30.04.2026 / 911 | 11 |
| [İTÜ Toplumsal Katkı Yönetişimi Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-toplumsal-katk%C4%B1-y%C3%B6neti%C5%9Fimi-y%C3%B6nergesi.pdf?sfvrsn=dd733acb_0) | Senato esası/yönerge | 24.09.2026 / 923 | 17 |
| [İTÜ Kalite Güvencesi Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-kalite-g%C3%BCvencesi-y%C3%B6nergesi---875.pdf?sfvrsn=a7a3a951_0) | Senato esası/yönerge | 06.02.2025 / 875 | 22 |
| [İTÜ Sürekli Eğitim Merkezi Eğitim Programları Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-s%C3%BCrekli-e%C4%9Fitim-merkezi-e%C4%9Fitim-programlar%C4%B1-y%C3%B6nergesi---866.pdf?sfvrsn=b45a35db_0) | Senato esası/yönerge | 17.10.2024 / 866 | 18 |
| [İTÜ Tarafından Fahri Doktor Unvanı Verilmesine İlişkin Senato Esasları](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-taraf%C4%B1ndan-fahri-doktor-unvan%C4%B1-verilmesine-ili%C5%9Fkin-senato-esaslar%C4%B1.pdf?sfvrsn=d3591f58_0) (taranmış, OCR) | Senato esası/yönerge | – | 5 |
| [İTÜ Araştırma Görevlilerinin Fakülte Ve Üniversite Kurullarında Temsiline İlişkin Esaslar](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-ara%C5%9Ft%C4%B1rma-g%C3%B6revlilerinin-it%C3%BC'n%C3%BCn-fak%C3%BClte-ve-%C3%BCniversite-kurullar%C4%B1nda-temsiline-ili%C5%9Fkin-esaslar---251.pdf?sfvrsn=aae72538_0) | Senato esası/yönerge | 15.01.1998 / 251 | 8 |
| [İTÜ Erasmus+ Personel Hareketliliği Uygulama Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/it%C3%BC-erasmus-personel-hareketlili%C4%9Fi-uygulama-y%C3%B6nergesi-898.pdf?sfvrsn=4c37092a_0) | Senato esası/yönerge | 05.12.2025 / 898 | 11 |
| [İTÜ İdari Personel Naklen Tayin Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-idari-personel-naklen-tayin-y%C3%B6nergesi---916.pdf?sfvrsn=afb5c49b_0) | Senato esası/yönerge | – | 15 |
| [İTÜ Hizmet İçi Eğitim Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-hizmet-i%C3%A7i-e%C4%9Fitim-y%C3%B6nergesi---670.pdf?sfvrsn=dfd4b5ee_0) (taranmış, OCR) | Senato esası/yönerge | 15.02.2018 / 670 | 31 |
| [İTÜ Personel Servis Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-personel-servis-y%C3%B6nergesi.pdf?sfvrsn=83b451ec_0) | Senato esası/yönerge | – | 10 |
| [İTÜ Kamu Konutları Esasları](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-kamu-konutlar%C4%B1-esaslar%C4%B1.pdf?sfvrsn=2b9eba62_0) (taranmış, OCR) | Senato esası/yönerge | 19.12.2024 / 871 | 26 |
| [İTÜ Sağlık Kültür Ve Spor Daire Başkanlığı Anaokulu Yönergesi](https://sks.itu.edu.tr/docs/librariesprovider99/yonergeler/anaokulu-yonergesi.pdf?sfvrsn=55a96d3f_6) | Senato esası/yönerge | 06.07.2023 / 838 | 43 |
| [İTÜ İş Sağlığı Ve Güvenliği İç Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-i%C5%9F-sa%C4%9Fl%C4%B1%C4%9F%C4%B1-ve-g%C3%BCvenli%C4%9Fi-i%C3%A7-y%C3%B6nergesi---744.pdf?sfvrsn=1360f4e2_0) (taranmış, OCR) | Senato esası/yönerge | – | 38 |
| [İTÜ Ön Mali Kontrol Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-%C3%B6n-mali-kontrol-y%C3%B6nergesi---883d88f3addb2fa4bafa5a167773c230ff4.pdf?sfvrsn=3ada3b50_0) | Senato esası/yönerge | 04.06.2025 / 883 | 27 |
| [İTÜ Elektronik Belge Yönetim Sistemi Ve İmza Yetkileri Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-elektronik-belge-y%C3%B6netim-sistemi-ve-imza-yetkileri-y%C3%B6nergesi---714.pdf?sfvrsn=4edc9ca0_0) (taranmış, OCR) | Senato esası/yönerge | 07.11.2019 / 714 | 28 |
| [İTÜ Resmi Taşıt Kullanım Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-resmi-ta%C5%9F%C4%B1t-kullan%C4%B1m-y%C3%B6nergesi---674.pdf?sfvrsn=a2ff1345_0) (taranmış, OCR) | Senato esası/yönerge | 09.04.2018 / 674 | 10 |
| [İTÜ Taşınmazlar Üzerinde İrtifak Hakkı Tesisi Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-ta%C5%9F%C4%B1nmazlar-%C3%BCzerinde-irtifak-hakk%C4%B1-tesisi-y%C3%B6nergesi---709.pdf?sfvrsn=32f09444_0) (taranmış, OCR) | Senato esası/yönerge | 29.08.2019 / 709 | 58 |
| [İTÜ Güvenlik Soruşturması Ve Arşiv Araştırması Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-g%C3%BCvenlik-soru%C5%9Fturmas%C4%B1-ve-ar%C5%9Fiv-ara%C5%9Ft%C4%B1rmas%C4%B1-y%C3%B6nergesi---693.pdf?sfvrsn=aabe8c64_0) (taranmış, OCR) | Senato esası/yönerge | 17.01.2019 / 693 | 14 |
| [İTÜ Yabancı Uyruklu Öğretim Elemanı İnceleme, Değerlendirme Ve Ücret Belirleme Komisyonu Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-yabanc%C4%B1-uyruklu-%C3%B6%C4%9Freti-eleman%C4%B1-inceleme-de%C4%9Ferlendirme-ve-%C3%BCcret-belirleme-komisyonu---811.pdf?sfvrsn=425c6eec_0) (taranmış, OCR) | Senato esası/yönerge | 14.09.2022 / 811 | 12 |
| [İTÜ 375 Sayılı Khk Geçici 23. Madde Uyarınca Sürekli Kadrolara Geçirilen İşçiler Hakkında Disiplin Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-375-say%C4%B1l%C4%B1-khk-ge%C3%A7ici-23-madde-uyar%C4%B1nca-s%C3%BCrekli-kadrolara-ge%C3%A7irilen-i%C5%9F%C3%A7iler-hakk%C4%B1nda-disiplin-y%C3%B6nergesi---701.pdf?sfvrsn=2752fd60_0) (taranmış, OCR) | Senato esası/yönerge | 25.04.2019 / 701 | 1 |
| [İTÜ İç Denetim Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-i%C3%A7-denetim-y%C3%B6nergesi---2569---2017.pdf?sfvrsn=c0721a9d_0) (taranmış, OCR) | Senato esası/yönerge | 02.11.2017 / 2569 | 62 |
| [İTÜ Risk Stratejisi Belgesi Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-risk-stratejisi-belgesi-y%C3%B6nergesi---666.pdf?sfvrsn=5b8ac02d_0) (taranmış, OCR) | Senato esası/yönerge | 19.12.2017 / 666 | 25 |
| [İTÜ İç Kontrol İzleme Ve Yönlendirme Kurulu Çalışma Esas Ve Usulleri Hakkında Yönerge](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-izleme-ve-y%C3%B6nlendirme-kurulu-%C3%A7al%C4%B1%C5%9Fma-esas%C4%B1-ve-usulleri-hakk%C4%B1nda-y%C3%B6nerge---659.pdf?sfvrsn=7c6f042d_0) (taranmış, OCR) | Senato esası/yönerge | 24.08.2017 / 659 | 9 |
| [İTÜ Bilgi İşlem Daire Başkanlığı Görev Ve Çalışma Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-g%C3%B6rev-ve-%C3%A7al%C4%B1%C5%9Fma-y%C3%B6nergesi---769.pdf?sfvrsn=cda75fa3_0) (taranmış, OCR) | Senato esası/yönerge | 22.04.2021 / 769 | 1 |
| [İTÜ Muhasebe Kesin Hesap Ve Raporlama Biriminin Çalışma Usul Ve Esasları Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-muhasebe-kesin-hesap-ve-raporlama-biriminin-%C3%A7al%C4%B1%C5%9Fma-usul-ve-esaslar%C4%B1-y%C3%B6nergesi---2013.pdf?sfvrsn=6eb913a4_0) (taranmış, OCR) | Senato esası/yönerge | – | 51 |
| [İTÜ Bütçe Ve Performans Programı İşlemleri Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-b%C3%BCt%C3%A7e-ve-performans-program%C4%B1-i%C5%9Flemleri-y%C3%B6nergesi---2009.pdf?sfvrsn=a28f232_0) (taranmış, OCR) | Senato esası/yönerge | – | 24 |
| [İTÜ Yapı İşleri Ve Teknik Daire Başkanlığı Yönergesi](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/default-document-library/istanbul-teknik-%C3%BCniversitesi-yap%C4%B1-i%C5%9Fleri-ve-teknik-daire-ba%C5%9Fkanl%C4%B1%C4%9F%C4%B1-y%C3%B6nergesi---379.pdf?sfvrsn=610ecf1b_0) (taranmış, OCR) | Senato esası/yönerge | 05.04.2018 / 379 | 18 |
| [İTÜ Öğretim Üyelerinin Vakıf Üniversitesi Ders Görevlendirme Esasları](https://pdb.itu.edu.tr/docs/librariesprovider175/default-document-library/istanbul-teknik-üniversitesi-öğretim-üyelerinin-vakıf-üniversitesi-ders-görevlendirme-esasları.pdf?sfvrsn=0) (taranmış, OCR) | Senato esası/yönerge | – | 1 |
| [İTÜ Uygulama-araştırma (uyg-ar) Merkezleri Yönetmeliği](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/yonetmelikler/yonetmelik01.pdf) | İTÜ yönetmeliği (yalnızca Resmî Gazete’de) | – | 17 |
| [İTÜ Su Kirlenmesi Araştırmaları Ve Kontrolü Türk Milli Komitesi Yönetmeliği](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/yonetmelikler/yonetmelik02.pdf) | İTÜ yönetmeliği (yalnızca Resmî Gazete’de) | – | 12 |
| [İTÜ Arşiv Yönetmeliği](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/yonetmelikler/yonetmelik03.pdf) | İTÜ yönetmeliği (yalnızca Resmî Gazete’de) | – | 28 |
| [İTÜ Otomatik Kontrol Türk Milli Komitesi Yönetmeliği](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/yonetmelikler/yonetmelik04.pdf) | İTÜ yönetmeliği (yalnızca Resmî Gazete’de) | – | 13 |
| [İTÜ Hava İle Çalışan Motorlar Türk Milli Komitesi Yönetmeliği](https://yaziisleri.itu.edu.tr/docs/librariesprovider22/yonetmelikler/yonetmelik05.pdf) | İTÜ yönetmeliği (yalnızca Resmî Gazete’de) | – | 9 |
| [Yükseköğretim Kurumlarında Önlisans Ve Lisans Düzeyindeki Programlar Arasında Geçiş, Çift Anadal, Yan Dal İle Kurumlar Arası Kredi Transferi Yapılması Esaslarına İlişkin Yönetmelik](https://www.mevzuat.gov.tr/MevzuatMetin/yonetmelik/7.5.13948.pdf) | YÖK çerçeve yönetmeliği | – | 30 |
| [Yükseköğretim Kurulu Lisansüstü Eğitim Ve Öğretim Yönetmeliği](https://www.mevzuat.gov.tr/MevzuatMetin/yonetmelik/7.5.21510.pdf) | YÖK çerçeve yönetmeliği | – | 40 |
