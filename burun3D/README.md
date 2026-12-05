# Burun3D — Fotoğraftan kişiye özgü 3D burun simülasyonu

Çalıştırma (yalnız bu makineden erişilir, fotoğraflar dışarı gönderilmez — KVKK):

```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Tarayıcı: http://127.0.0.1:8000

macOS (Apple Silicon, geliştirme): `bash setup_mac.sh` → `bash run.sh`. Cihaz otomatik seçilir
(Windows NVIDIA → `cuda`, Mac → `mps`, yoksa `cpu`; `BURUN3D_DEVICE` ile zorlanabilir).

## Toplu veri yükleme

Fotoğrafları açılarına göre ayırmanız gerekmez. Toplu yükleme alanından istediğiniz sayıda fotoğraf ve varsa bir video seçin; ardından **3D modeli oluştur** düğmesine basın. Sistem fotoğrafların açılarını analiz eder, aynı açıdaki adaylar arasından uygun olanları ve videodan net, farklı açılı kareleri seçer. Ön, sağ çapraz ve sol çapraz fotoğrafların ayrı ayrı verilmesi zorunlu değildir. İsterseniz elle yerleştirme alanlarını da kullanabilirsiniz.

Görünmeyen yüz bölgeleri yüklenen veriden ölçülemez; farklı açılardan net görüntüler modelin kişiye benzerliğini artırır. Kullanılabilir yüz verisi bulunamazsa model üretilmez ve hata nedeni gösterilir.

## Göz, burun ve kulak dokusu

Gözler ve burun için, görünürlük yeterliyse aynı ön fotoğraf tercih edilir; farklı bakış veya göz kırpma anları üst üste harmanlanmaz. Kulaklar FaceXlib BiSeNet ile fotoğraflarda ayrı bölge olarak ayrıştırılır. Kulak pikselleri yanak ve saç yüzeylerinden dışlanır; kulak çevresinde yerel görüntü hizalaması uygulanır. Göz ve burun bölgeleri bu hizalamadan korunur.

Kulak geometrisindeki düzeltme yalnız birden fazla açıdan yeterince tutarlı ölçüm varsa kabul edilir. Kulak kökü ve çevredeki yüz sabit tutulur; ters dönen veya çöken üçgen oluşturan adaylar reddedilir. Fotoğraflarda kulağın örttüğü yüzeyin tamamlanması düşük güvenle kullanılır ve `meta.json` içindeki `info.ear_texture_completion` alanına kaydedilir. Bu alanlar doğrudan ölçülmüş yüzey dokusu değildir. Orijinal yüklemeler değiştirilmez.

Doğrulama: `.venv/bin/python tools/test_face_regions.py`; bir çıktı üzerinde burun araçları için `.venv/bin/python tools/test_tools.py sessions/<kişi>/<oturum>`.

## Fotoğraf üzerinde simülasyon
Model ekranında **"Fotoğraf üzerinde"**: düzenlenen 3D burun, kişinin kendi fotoğrafının kamerasından çizilir ve her
piksel orijinal yüzey noktasının fotoğraftaki yerinden örneklenir. Değişmeyen pikseller fotoğrafın kendisidir
(düzenleme yokken fark 0 piksel); burun gerçek ten dokusuyla yer değiştirir; burun küçülünce açılan alan LaMa ile
doldurulmuş arka plandan gelir. Tek / yan yana / perde, 5 girdi açısı, sürükle-kaydır, tekerlekle yakınlaştır.
Model ile fotoğrafın burun silüeti uyumu her fotoğraf için ölçülür (`meta.json` → `photos.items[].align_px`); 5 px'ten
kötü olan açılar bu modda gösterilmez (kamera hatası varsa model burnu gerçek burnun yanında çizilirdi).

## Modeller, veriler ve lisanslar

| Bileşen | Kaynak | Lisans | Ticari kullanım |
|---|---|---|---|
| MediaPipe Face Landmarker, Selfie Multiclass | Google | Apache 2.0 | Evet |
| FLAME 2023 Open (şekil/ifade modeli) | MPI-IS, flame.is.tue.mpg.de | CC-BY-4.0 | Evet (atıf) |
| FLAME_masks.pkl, mediapipe_landmark_embedding.npz | MPI-IS FLAME sitesi | FLAME site lisansı | **Kontrol edilecek** |
| **UV açılımı (`assets/flame/flame_uv.npz`)** | **Bize ait** — `tools/make_uv.py` (yüz: kendi LSCM kodumuz, diğer bölgeler: xatlas) | Proje lisansı | Evet |
| FLAME doku uzayı / albedo | — | ticari değil | **KULLANILMIYOR** |
| VGGT kodu | facebookresearch/vggt | repo lisansı | repo lisansına bağlı |
| VGGT-1B ağırlıkları (`assets/vggt/model.pt`) | facebook/VGGT-1B | **ticari değil (non-commercial)** | **Hayır** — yalnız yarışma/araştırma |
| FaceXlib BiSeNet (`assets/mediapipe/parsing_bisenet.pth`) | xinntao/facexlib — 19 yüz bölgesini ayırır; kulak dokusunun yanak/saça kopyalanmasını engeller | MIT (kod; ağırlıklar kaynak model koşullarına bağlı) | Kaynak model koşullarına bağlı |
| LaMa big-lama (TorchScript, `assets/lama/big-lama.pt`) | advimman/lama, HF fashn-ai/LaMa | Apache 2.0 | Evet |
| three.js 0.187.0 (`frontend/vendor/three`) | mrdoob/three.js | MIT | Evet |
| xatlas (python) | jpcy/xatlas | MIT | Evet |
| PyTorch, OpenCV, NumPy, SciPy, trimesh, pygltflib, FastAPI | — | BSD / Apache / MIT | Evet |

UV açılımı: FLAME paketinde UV koordinatlı şablon yok; FLAME'in kendi doku uzayı ticari olmayan lisanslı olduğu
için kullanılmadı. UV açılımını kendimiz ürettik: yüz bölgesi tek parça (dikişsiz, burun orta çizgisi kesilmez),
yüze ~2,2 kat texel yoğunluğu (4096 dokuda ~10,7 texel/mm).
