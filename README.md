# BeeChat — İTÜ Mevzuat Asistanı

İTÜ yönetmelikleri ve atıf yapılan kanunlar üzerinde çapraz referanslı RAG. Tüm model çağrıları (sohbet,
embedding, konu sınıflandırma) tek bir NVIDIA NIM anahtarıyla yapılır; vektör veritabanı Qdrant'tır.

Modeller (varsayılan): sohbet `qwen/qwen4-35b-a3b`, embedding `nvidia/nemotron-3.5-embed-1b`, konu
sınıflandırıcı `google/gemma-3-12b-it`. NVIDIA katalogu sık değiştiği için `python -m rag.doctor` her
modeli gerçek bir istekle yoklar; `start.py` bunu her açılışta yapar ve çalışmayanın yerine adaylardan
çalışanı seçer. NVIDIA'nın rerank uç noktası 05.2026'da kapandı; rerank şu an kapalıdır.

```
Open WebUI ──► API (FastAPI) ──► guard ──► Qdrant (hibrit erişim + atıf genişletme)
 hesap/oturum   anahtar, hız sınırı         NVIDIA: embedding → LLM          
```

## Hızlı başlangıç (tek komut, Docker gerekmez)

```bash
pip install -r requirements.txt
cp .env.example .env          # yalnızca NVIDIA_API_KEY satırını doldurun (build.nvidia.com, ücretsiz)
python start.py               # indeksi kurar (ilk sefer birkaç dk) ve http://127.0.0.1:8000 adresini açar
```

- Anahtarsız deneme: `python start.py --demo` (embedding/rerank/LLM yerine basit yerel taklitler; yalnızca
  arayüz ve akışı göstermek için, yanıt kalitesi gerçek sistemi yansıtmaz).
- Aynı ağdaki cihazlardan erişim (ör. sunumda telefonlar): `HOST=0.0.0.0 python start.py`.
- Web arayüzü: soru / durum analizi modu, akışlı yanıt, mevzuat.gov.tr bağlantılı kaynaklar, uyarı metni.
  Anahtarsız `/ui/chat` ucu IP başına hız sınırlıdır; vekil arkasında `TRUST_PROXY=1` verin.
- Vektörler `./qdrant_data` klasöründe dosya olarak tutulur (`QDRANT_PATH`); Qdrant sunucusu gerekmez.

## Doğruluk ölçümü

```bash
python tools/eval_retrieval.py -v            # gerçek sistem: 29 altın soru (eval/gold.jsonl)
python tools/eval_retrieval.py --offline     # anahtarsız taban çizgi
```

Çevrimdışı taban çizgi (yerine konan basit modellerle, 29 soru): doğru madde ilk 6 kaynakta %72,
ilk sırada %35. NVIDIA modelleriyle ölçüm henüz yapılmadı.

## Kurulum (Docker, ~100 kullanıcı)

```bash
cp .env.example .env     # NVIDIA_API_KEY gir; diğer üç gizli anahtarı `openssl rand -hex 32` ile üret
docker compose up -d qdrant
docker compose run --rm api python -m rag.run_index    # bir kez; ~10 bin madde
docker compose up -d                                   # Open WebUI → http://localhost:3000
```

Alan adıyla HTTPS: `.env` içine `DOMAIN=...` ve `WEBUI_BIND=127.0.0.1` yazıp `docker compose --profile https up -d`.
Öneri: 2 vCPU / 4 GB RAM (Open WebUI en büyük pay; API ~300 MB, Qdrant ~500 MB) — ölçülmemiş tahmin.

## Yerel geliştirme

```bash
pip install -r requirements-dev.txt
docker run -d -p 6333:6333 qdrant/qdrant
export NVIDIA_API_KEY=nvapi-... QDRANT_URL=http://localhost:6333 ALLOW_NO_AUTH=1
python -m rag.run_index && python -m rag.run_query "Doktora azami öğrenim süresi nedir?"
uvicorn api.main:app --port 8000          # API
pip install -r requirements-chainlit.txt && chainlit run app.py   # isteğe bağlı geliştirme arayüzü (auth yok)
pytest && ruff check .
```

## Güvenlik ve konu dışı koruması

- API `API_KEYS` olmadan açılmaz; Open WebUI ile yalnızca compose ağında konuşur, dışarıya port açılmaz.
- Kullanıcı başına dakika/gün sınırı (`X-OpenWebUI-User-Id`), global eşzamanlılık sınırı ve sınırlı kuyruk;
  NVIDIA'ya giden toplam istek `NVIDIA_RPM` ile sınırlanır.
- Mesaj sırası: kural kapısı (boş/uzun/injection/selamlama) → önbellek → LLM sınıflandırıcı
  (mevzuat / konu dışı / manipülasyon) → erişim → alaka eşiği → üretim. Konu dışı isteklerde sabit yanıt döner,
  yanıt üretilmez. Kaynaklar `<kaynak>` etiketleriyle veri olarak verilir.
- İçerik günlüğe yazılmaz; yalnızca kullanıcı özeti (hash), mod, sonuç ve süre.
- Eşik ayarı: `python tools/calibrate_guard.py` çıktısındaki `RELEVANCE_MIN` değerini `.env`'e yazın.

## Veri kontrolü

```bash
python tools/check_data.py                       # LLM'siz: ID, boyut, sızıntı, atıf çözümü, madde boşlukları
python tools/validate_llm.py --list-models       # NVIDIA'daki Qwen modelleri
python tools/validate_llm.py --model <id> --dry-run   # token ve süre tahmini
python tools/validate_llm.py --model <id>        # madde bazlı atomik denetim → reports/llm_validation.jsonl
```

---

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
