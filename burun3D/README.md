# Estetik3D — Fotoğraftan kişiye özgü 3D burun simülasyonu

Telefonla çekilmiş birkaç fotoğraftan (isteğe bağlı kısa video ile) **kişinin kendisi gibi görünen, kendi ten
dokusu giydirilmiş 3D kafa** üretir; burnu 12 araçla **mm / derece** cinsinden düzenletir ve sonucu standart
görünümlerde **öncesi / sonrası** olarak karşılaştırır.

Marmara Bölgesi Yapay Zekâ Hackathonu (5–6 Aralık 2026, Pro Sicht iş birliği) için geliştirildi.
Ekip: Mehmet Salih Tüysüz · Kadir Duyan · Bartu Dönmez — Repo: https://github.com/m-salihtysz/3D-ESTETIK
Sunucu yalnız `127.0.0.1` üzerinde çalışır; **fotoğraflar bu bilgisayardan dışarı gönderilmez** (KVKK).

---

## İçindekiler
1. [Özellikler](#1-özellikler)
2. [Gereken donanım](#2-gereken-donanım)
3. [Kurulum](#3-kurulum)
4. [Çalıştırma ve kullanım](#4-çalıştırma-ve-kullanım)
5. [Mimari](#5-mimari)
6. [Kullanılan modeller ve lisanslar](#6-kullanılan-modeller-ve-lisanslar)
7. [Kişisel veriler (KVKK)](#7-kişisel-veriler-kvkk)
8. [Doğrulama ve testler](#8-doğrulama-ve-testler)
9. [Bilinen sınırlar](#9-bilinen-sınırlar)
10. [Sunum](#10-sunum)

---

## 1. Özellikler

| Kod | Gereksinim | Uygulamada |
|---|---|---|
| F1 | Üç fotoğraf (ön, sağ çapraz, sol çapraz) yükleme | Toplu yükleme (açılar otomatik bulunur) + isteğe bağlı açılara elle yerleştirme alanları ve örnek poz çizimleri; ±90° profil ve video alanı |
| F2 | Eksik / uygunsuz fotoğrafta anlaşılır uyarı | Yüz bulunamadı, bulanık, karanlık / parlak / dengesiz ışık, küçük / kesik kadraj, açık ağız / gülümseme; eksik temel açı uyarısı ("Yine de devam et" seçeneğiyle); çekim ipucu (gözlüksüz, alın açık) |
| F3 | Kişiye özgü 3D kafa, kişinin kendi burnu | FLAME şablonu çok açılı yüz noktalarıyla oturtulur; burun bölgesi fotoğraf silüeti ve yüz noktalarıyla ayrıca ince ayarlanır |
| F4 | Kişinin fotoğraflarından ten dokusu | Fotoğraflar UV haritasına izdüşürülür; görünürlük, renk eşitleme ve çok bantlı harmanlama |
| F5 | Fare / dokunmayla döndürme ve yakınlaştırma | three.js OrbitControls |
| F6 | 6 temel burun aracı, mm / derece | Sırt kemeri, uç çıkıklığı, uç kalkıklığı, uç genişliği, kanat tabanı genişliği, sırt genişliği |
| F7 | Araç seçilince referans görünüm | Kamera aracın görünümüne yumuşakça döner (profil / ön / alt / çapraz) |
| F8, F9 | Öncesi / sonrası yan yana ve perde | Aynı kamerayla yan yana; sürüklenebilir perde (kaydırmalı) |
| F10 | 6 standart görünüm tek tıkla | Ön 0°, sağ / sol 45°, sağ / sol profil 90°, alt |
| F11 | Geri al, sıfırla | Geri al (Ctrl+Z) ve Sıfırla |
| F12 | Dokulu model + değişiklik JSON dışa aktarma | Düzenlenmemiş dokulu GLB, düzenlenmiş GLB, değişiklik JSON'u; **Teslim paketi (ZIP)** hepsini tek dosyada verir |
| F13 | Kısa video ile model | Videodan net ve farklı açılı kareler seçilir; JSON'da `video_used`, `video_frames_used` |
| F14 | 6 ek burun aracı | Kök, uzunluk, delikler arası köprü, kanat açıklığı, eğrilik düzeltme (%), uç üstü çukurluğu |
| F15 | Ölçüm çizgileri | Alın–burun açısı, burun–dudak açısı, uç çıkıklığı, burun uzunluğu, kanat ve uç genişliği, orta çizgiden sapma (önden), delikler arası köprü (yandan) |
| F16 | mm cinsinden renkli fark haritası | Öncesi–sonrası köşe farkı, mm ölçekli renk lejantı |
| F17 | 6 görünüm PNG / PDF pafta | Tek sayfa, öncesi / sonrası, araç değerleri ve ölçümler |
| F18 | Yüklemeden modele geçen sürenin gösterilmesi | Üst barda canlı süre sayacı |
| F19 | Mobil uyumlu arayüz | Telefon ve tablet düzeni (kaydırılabilir kişi sekmeleri ve araç çubuğu) |

Ek olarak: birden çok kişi (sekme olarak eklenir / silinir, sırayla kuyruğa alınır), kayıtlı modelleri yeniden açma,
**"Fotoğraf üzerinde"** görünümü (düzenlenen 3D burun kişinin kendi fotoğrafının kamerasından çizilir; 3D modelin
yerine geçmez, ona ek bir karşılaştırmadır).

---

## 2. Gereken donanım

| | Önerilen | Geliştirme ve testte kullanılan |
|---|---|---|
| İşlemci / GPU | NVIDIA GPU (CUDA, ≥ 8 GB VRAM) veya Apple Silicon (MPS) | Apple M4 (MPS) · ASUS TUF A16: Ryzen 9 8940HX + RTX 5070 Laptop 8 GB (CUDA, sm_120) |
| Bellek | 16 GB RAM | 16 GB RAM |
| Disk | ~3 GB (model dosyaları + Python ortamı) | |
| İşletim sistemi | macOS (Apple Silicon) veya Windows 10/11 | macOS (Apple M4), Windows (ASUS TUF A16) |
| Tarayıcı | Güncel Chrome, Edge, Safari veya Firefox (WebGL 2) | |

Cihaz otomatik seçilir: NVIDIA → `cuda`, Apple Silicon → `mps`, yoksa `cpu`. Zorlamak için ortam değişkeni:
`BURUN3D_DEVICE=cpu`. GPU şart değildir; CPU'da da çalışır, yalnız daha yavaştır.

---

## 3. Kurulum

### 3.1 macOS (Apple Silicon)
Önkoşul: [uv](https://github.com/astral-sh/uv) (`brew install uv`), Git.
```bash
bash setup_mac.sh
```
Betik `.venv` sanal ortamını (Python 3.12) kurar, `requirements.txt` ve PyTorch'u yükler, VGGT kodunu
`third_party/vggt` altına indirir ve `tools/download_models.py` ile model dosyalarını indirir.

### 3.2 Windows (PowerShell)
Önkoşul: Python 3.11 (veya uv), Git, RTX 50 serisi için NVIDIA sürücü ≥ 570.
```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup_env.ps1
```
Betik sanal ortamı kurar, PyTorch'u CUDA 12.8 (`cu128`) ile yükler, ardından bağımlılıkları ve model dosyalarını indirir.
`third_party/vggt/requirements.txt` **kurulmaz** (PyTorch'u eski sürüme düşürür); VGGT yalnız `sys.path`'e eklenir.

### 3.3 Model dosyaları
`tools/download_models.py` aşağıdakileri otomatik indirir (var olanı atlar):

| Dosya | Konum |
|---|---|
| MediaPipe Face Landmarker, Selfie Multiclass | `assets/mediapipe/` |
| FaceXlib BiSeNet (`parsing_bisenet.pth`) | `assets/mediapipe/` |
| LaMa (`big-lama.pt`) | `assets/lama/` |
| VGGT-1B (`model.pt`, isteğe bağlı; `--no-vggt` ile atlanır) | `assets/vggt/` |

**FLAME dosyaları elle indirilir** (lisans gereği repoda yoktur):
1. [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de) adresinde kayıt olun.
2. **FLAME 2023 Open** paketinden `flame2023_Open.pkl`, ayrıca `FLAME_masks.pkl` ve
   `mediapipe_landmark_embedding.npz` dosyalarını `assets/flame/` altına koyun (alt klasörlerde de bulunur).
3. Kendi UV açılımımızı üretin:
   ```bash
   .venv/bin/python tools/make_uv.py
   ```

Kurulumu doğrulamak için:
```bash
.venv/bin/python tools/check_env.py
```
(Windows'ta `.venv\Scripts\python.exe`.) VGGT ağırlığı ve CUDA satırları isteğe bağlıdır; çekirdek akış onlarsız çalışır.

---

## 4. Çalıştırma ve kullanım

```bash
bash run.sh            # macOS / Linux
```
```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000   # Windows
```
Tarayıcıda **http://127.0.0.1:8000** adresini açın. Farklı port için: `PORT=8001 bash run.sh`.

Akış:
1. **Kişi seçin** (üst bar). "+" ile ad vererek yeni kişi ekleyin, × ile listeden kaldırın.
2. **Fotoğrafları yükleyin.** Fotoğrafları ve varsa 5–10 sn videoyu toplu yükleme alanına bırakın; açılar
   otomatik bulunur. İsterseniz alttaki bölümden fotoğrafları açılara elle yerleştirin.
3. **3D modeli oluştur.** Eksik açı veya uygunsuz fotoğraf varsa uyarı çıkar; "Yine de devam et" ile sürdürebilirsiniz.
   İlerleme ve geçen süre ekranda görünür.
4. **Düzenleyin.** Sağdaki 12 kaydırıcı (değer anlık mm / derece). Araç seçilince kamera referans görünüme döner.
5. **Karşılaştırın.** Görünüm (Ön, ±45°, ±90°, Alt), Tek / Yan yana / Perde, Ölçümler, Fark haritası.
6. **İndirin.** Sağ üstteki **İndir** menüsü:
   - **Teslim paketi (ZIP):** `<kişi>_model.glb` (düzenlenmemiş, dokulu), `<kişi>_changes.json`,
     `<kişi>_model_duzenlenmis.glb`, `<kişi>_pafta.pdf`, `<kişi>_pafta.png`
   - Tek tek: GLB (düzenlenmemiş / düzenlenmiş), pafta PNG / PDF, değişiklikler JSON

Her oturum `sessions/<kişi>/<zaman>/` altına kaydedilir (`model.glb`, `texture.jpg`, `meta.json`, `changes.json`,
`pafta.png/pdf`). `changes.json` her düzenlemeden sonra güncellenir; arayüzden indirilen dosyaların bir kopyası
`exports/` alt klasörüne yazılır.

---

## 5. Mimari

```
Tarayıcı (frontend/, derlemesiz ES modülleri + three.js)        FastAPI (backend/app/main.py, 127.0.0.1)
 yükleme · kişi sekmeleri · 3D görüntüleyici · 12 araç   ── HTTP ──▶  iş kuyruğu (jobs.py, GPU'da sırayla)
 ölçüm · fark haritası · pafta · ZIP teslim paketi        ◀── GLB + meta.json ──  pipeline/run.py
```

Model üretim akışı (`backend/app/pipeline/`):

| # | Aşama | Modül | Ne yapar |
|---|---|---|---|
| 1 | Kalite kontrol | `quality.py` | MediaPipe 478 yüz noktası + dönüşüm matrisi → yaw / pitch; bulanıklık (Laplacian), ışık, kadraj, ifade; fotoğrafları açılara dağıtır |
| 2 | Video | `video.py` | Videodan net ve farklı açılı kareleri seçer |
| 3 | Segmentasyon | `seg.py`, `face_parse.py` | Selfie Multiclass (saç / ten / arka plan) ve BiSeNet (kulak dahil 19 yüz bölgesi) |
| 4 | Kaba oturtma | `flame.py`, `fit.py`, `camera.py`, `profile_cam.py` | FLAME 2023 Open şablonu, çok açılı yüz noktası kaybıyla şekil / ifade ve kamera pozları birlikte optimize edilir |
| 5 | Burun ince ayarı | `nose_fit.py` | Yalnız FLAME burun maskesindeki köşeler; burun yüz noktaları + profil silüeti, Laplacian düzenlemeyle |
| 6 | Güçlendirici (isteğe bağlı) | `vggt_stage.py` | VGGT nokta bulutu kalite kontrolünden geçerse burun derinliğine katkı verir, geçmezse atlanır |
| 7 | Kulak, saç | `ear_fit.py`, `hair.py` | Tutarlı ölçüm varsa kulak düzeltmesi; saç rengi ve hacmi |
| 8 | Hizalama | `align.py` | Göz çizgisi yatay, yüz orta çizgisi dikey |
| 9 | Doku | `texture.py`, `raster.py` | UV texel → 3D → her fotoğrafa izdüşüm, z-buffer görünürlük, renk eşitleme, çok bantlı harmanlama |
| 10 | Çıktı | `export.py`, `pafta.py`, `render.py`, `validate.py` | Dokulu GLB + `meta.json` (burun bölge ağırlıkları, ölçüm noktaları), pafta, doğrulama görselleri |
| 11 | Fotoğraf üzerinde | `photosim.py`, `lama.py` | Fotoğraf kamerası eşleştirmesi ve LaMa ile arka plan doldurma |

Burun araçları (`backend/app/nose/regions.py`): her araç FLAME topolojisinde tanımlı bir bölgeyi yumuşak geçişle
değiştirir (simetrik; eğrilik hariç). Tarayıcıda (`frontend/js/tools.js`) köşe tamponunda gerçek zamanlı uygulanır.
FLAME metre birimindedir: **1 mm = 0,001**; kaydırıcıdaki değer modelde birebir o kadar mm / derece değişimdir.
Mutlak ölçek göz bebekleri arası ~63 mm varsayımıyla kalibre edilir.

Klasör yapısı:
```
backend/app/            FastAPI sunucusu, iş kuyruğu, ayarlar
  pipeline/             model üretim aşamaları (yukarıdaki tablo)
  nose/                 burun bölgeleri, araçlar, profil ölçüm noktaları
frontend/               index.html, css/, js/ (main, viewer, tools, upload, pafta, photosim, zip, api)
  vendor/three/         three.js 0.187 (yalnız kullanılan dosyalar)
assets/                 model dosyaları (mediapipe/ repoda; flame/, lama/, vggt/ indirilir)
third_party/            face_parsing/ (FaceXlib BiSeNet kodu, MIT); vggt/ kurulumda indirilir
tools/                  kurulum, model indirme, UV üretimi, testler, ölçüm betikleri
docs/notlar.md          denenen / bırakılan yollar, ölçümler
docs/sunum/             yarışma sunumu (PPTX / PDF) ve konuşmacı notları
docs/rapor/             proje raporu (PDF / Markdown)
```

---

## 6. Kullanılan modeller ve lisanslar

| Bileşen | Kaynak | Lisans | Ticari kullanım |
|---|---|---|---|
| MediaPipe Face Landmarker, Selfie Multiclass | Google | Apache 2.0 | Evet |
| FLAME 2023 Open (şekil / ifade modeli) | MPI-IS, flame.is.tue.mpg.de | CC-BY-4.0 | Evet (atıf) |
| FLAME_masks.pkl, mediapipe_landmark_embedding.npz | MPI-IS FLAME sitesi (kayıtla indirilir, repoda yok) | FLAME sitesinin lisans koşulları | **Ticari kullanım için ayrıca kontrol edilmeli** |
| UV açılımı (`assets/flame/flame_uv.npz`) | **Bize ait**: `tools/make_uv.py` (yüz: kendi LSCM kodumuz, diğer bölgeler: xatlas) | Proje lisansı | Evet |
| FLAME doku uzayı / albedo | — | ticari değil | **KULLANILMIYOR** |
| VGGT kodu | facebookresearch/vggt | repo lisansı | repo lisansına bağlı |
| VGGT-1B ağırlıkları (`assets/vggt/model.pt`, isteğe bağlı) | facebook/VGGT-1B | **ticari değil (non-commercial)** | **Hayır**, yalnız yarışma / araştırma |
| FaceXlib BiSeNet kodu (`third_party/face_parsing`) ve ağırlığı (`parsing_bisenet.pth`) | xinntao/facexlib | MIT (kod); ağırlık kaynak model koşullarına bağlı | Kaynak model koşullarına bağlı |
| LaMa big-lama (`assets/lama/big-lama.pt`) | advimman/lama, HF fashn-ai/LaMa | Apache 2.0 | Evet |
| three.js 0.187.0 (`frontend/vendor/three`) | mrdoob/three.js | MIT | Evet |
| xatlas (python) | jpcy/xatlas | MIT | Evet |
| PyTorch, OpenCV, NumPy, SciPy, trimesh, pygltflib, FastAPI, Pillow | — | BSD / Apache / MIT | Evet |

Ücretli veya kapalı bir 3D üretim / rekonstrüksiyon API'si kullanılmaz; tüm modeller bu bilgisayarda çalışır.
UV açılımı: FLAME paketinde UV koordinatlı şablon yok; FLAME'in kendi doku uzayı ticari olmayan lisanslı olduğu için
kullanılmadı. UV açılımını kendimiz ürettik: yüz bölgesi tek parça (dikişsiz, burun orta çizgisi kesilmez), yüze
~2,2 kat texel yoğunluğu (4096 dokuda ~10,7 texel/mm).

---

## 7. Kişisel veriler (KVKK)

- Sunucu yalnız `127.0.0.1`'de dinler; fotoğraflar, videolar ve üretilen modeller hiçbir dış sunucuya gönderilmez.
  ZIP teslim paketi de tarayıcıda oluşturulur.
- Yüz fotoğrafı içeren klasörler (`sessions/`, `data/`, `logs/`, `checkpoints/`) ve model dosyaları `.gitignore` ile
  repodan dışlanmıştır.
- Gönüllü fotoğrafları ve onlardan üretilen modeller etkinlik sonunda silinir: `sessions/` ve `data/` klasörleri.
- Tarayıcı yalnız kişi adlarını ve kayıtlı model yollarını saklar (localStorage); fotoğraf saklamaz.

---

## 8. Doğrulama ve testler

| Komut | Ne doğrular |
|---|---|
| `.venv/bin/python tools/check_env.py` | Kurulum: kütüphaneler, cihaz, model dosyaları |
| `.venv/bin/python tools/test_step2.py` | Kalite kontrol, video kare seçici, sunucu ve iş kuyruğu |
| `.venv/bin/python tools/test_step3.py` | Tüm akış (sentetik FLAME ile), 12 aracın mm / derece tabanları |
| `.venv/bin/python tools/test_face_regions.py` | Göz, burun, kulak dokusu bölgeleri |
| `.venv/bin/python tools/test_tools.py sessions/<kişi>/<oturum>` | Bir çıktı üzerinde burun araçları (yırtılma, katlanma, mm doğruluğu) |
| `.venv/bin/python tools/test_tool_ranges.py` | Araç aralıklarında üçgen katlanması olmaması |
| `.venv/bin/python tools/render_session.py sessions/<kişi>/<oturum>` | 6 görünüm kontrol görseli |
| `.venv/bin/python tools/run_folder.py <klasör> --person <kişi>` | Arayüzsüz, bir klasördeki fotoğraflardan model üretir |

Kaydırıcı doğruluğu: araç değeri ile modeldeki köşe yer değiştirmesi karşılaştırılır (ör. kemer −4 mm → en büyük
yer değiştirme 4,00 mm).

---

## 9. Bilinen sınırlar

- **Mutlak ölçek** göz bebekleri arası ~63 mm varsayımıyla kalibre edilir; kişinin gerçek değeri farklıysa mm
  değerleri orantılı olarak sapar.
- **Görünmeyen bölgeler** (kafa arkası, fotoğraflarda kulağın örttüğü yüzey) ölçülemez; kişinin kendi saç ve ten
  dokusundan düşük güvenle tamamlanır ve `meta.json`'a kaydedilir.
- **VGGT** gerçek fotoğraflarda kalite kontrolünden çoğunlukla geçemez ve atlanır; akış onsuz çalışır.
- **Burun uzunluğu** aracının üst sınırı, burnun alt kısmı dudağa doğru katlanmasın diye kişiye göre daraltılabilir
  (ör. +5 yerine +3,9 mm).
- **Delikler arası köprü ölçümü** burun deliği kenarından değil, kanat tabanı hizasından ölçülür; klinik "kolumella
  görünürlüğü" değerinden büyük çıkar, değişimi ise araçla birebir izler.
- Simülasyondur; tıbbi tanı veya cerrahi sonuç garantisi vermez.

---

## 10. Sunum

| Dosya | İçerik |
|---|---|
| `docs/sunum/Estetik3D_Hackathon_Sunum.pptx` / `.pdf` | Yarışma şablonuyla 7 slayt: kapak, çözüm akışı, fotoğraf–model karşılaştırması, canlı demo, hız ve donanım, sınırlar / lisanslar / kişisel veri, kapanış; her slaytta konuşmacı notu |
| `docs/sunum/Estetik3D_Sunum.pdf` / `.html`, `Konusmaci_Notlari.md` | İlk sunum taslağı ve konuşma metni |
| `docs/rapor/Estetik3D_Proje_Raporu.pdf` / `.md` | Proje raporu: yaklaşım, mimari, doğrulama, süreler, denenen yollar, lisanslar |
