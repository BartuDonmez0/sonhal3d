# Jüri notları — denenen / bırakılan yollar, süreler

## Faz 1 / Adım 1 — Ortam (5 Aralık)
- Makinede `py` başlatıcısı ve Python 3.11 yoktu → `uv python install 3.11` ile kuruldu; `setup_env.ps1` artık
  sırasıyla `py -3.11` → `uv` → PATH'teki python'u dener.
- `uv` kendi sertifika deposuyla TLS hatası verdi (`UnknownIssuer`, araya giren güvenlik yazılımı) → `--system-certs`.
- Windows uzun yol desteği kapalı: çok uzun klasör yolunda pip, `pkg_resources\tests\...` dosyasını yazamadı.
  Proje kısa yola taşındı (`Desktop\burun3d`). Projeyi derin bir klasöre koymayın.
- PowerShell 5.1'de native komut hatası betiği durdurmuyordu → her adımdan sonra `$LASTEXITCODE` kontrolü.

## Faz 1 / Adım 2 — Kalite kontrol + video + FastAPI
- Yaw işaret kuralı (rapor 6.1 çizimi): +45/+90 = burun görüntünün **sağına** bakıyor.
  Matristen yaw = atan2(fwd.x, fwd.z); 2D burun kayması ile işaret çelişirse 2D'ye güvenilir (`pose_source=2d_override`).
- Bulanıklık: yüz kırpımı 256 px yüksekliğe ölçeklenip Laplacian varyansı (ölçekten bağımsız). Eşikler 25 (hata) / 60 (uyarı)
  — geliştirme setiyle ayarlanacak.
- Profil (±90°) fotoğraflarda MediaPipe yüz bulamayabilir → hata değil uyarı; siluet aşaması yine kullanır.
- Telefon fotoğrafları: EXIF yönü uygulanıyor, HEIC destekli (pillow-heif).
- Video: her 3. kare (uzun videoda en fazla 150 kare), 640 px'te tespit, keskinlik tam çözünürlükte.
  Kova önceliği ±90 → ±67.5 → ±22.5 → ±45 → 0; her kovada en net kare; 4–6 kare.
- Sunucu yalnız 127.0.0.1 (KVKK). Kuyruk tek GPU iş parçacığı, Kişi 1 → 2 → 3 sırayla.

- VGGT indirmesi (huggingface_hub/xet) 56 MB'ta 20+ dk takıldı → durduruldu, `curl -C -` ile kaldığı yerden.

## Faz 1 / Adım 3–4 — 3D akış + burun araçları (Python)
- Rasterleştirme saf NumPy (sınır kutusu boyutuna göre kovalanmış vektörlü üçgen testi) — pytorch3d/nvdiffrast yok.
- Fit: landmark kaybı "uzun kenarı 1000 px görüntüde piksel" biriminde, 4 px üstü Huber. İlk denemede normalize birimde
  kayıp ~1e-5, şekil düzenlemesi ~1e-3 → fit 9–14 px kalıyordu; birim düzeltilince 1,9–2,4 px (gürültü 1,5 px).
- Profil fotoğrafında yüz noktası yoksa kamera siluetten: önce burun DIŞI orta çizgi (alın/dudak/çene) siluete
  oturtulur, sonra burun köşeleri; böylece burun kamerayı kendine çekmez.
- Burun ince ayarı: yalnız maske köşeleri, sınırda ağırlık → 0, kenar-Laplacian + zayıf simetri, en fazla 6 mm.
- Araç birimi tanımı (jüri sorusu 5): kaydırıcı değeri = bölgedeki EN BÜYÜK yer değiştirme (referans köşe meta.json'da
  `ref`); genişliklerde iki ayna-eş referans köşe arası x mesafesinin değişimi; uç kalkıklığında uç noktasının
  subnasale etrafındaki dönüş açısı. Test: `tools/test_step3.py` her aracı ölçer (hepsi ±%2 içinde).
- Simetrik araçlar: ağırlık alanı ayna eşleriyle ortalanır, genişlik alanı anti-simetrikleştirilir → sol/sağ ±1,00 mm.
  Eğrilik düzeltme yüz orta çizgisine (x=0) göre; sentetik asimetrik burunda 2,77 → 0,66 mm.
- Sentetik test (sahte FLAME, 5 görünüm): yüz 1,67 mm, burun 0,95 mm hata (ortalama burun olsaydı 14,9 mm).

## Gerçek veri (kendi fotoğraflarımız, 5 Aralık)
- Yaw işareti doğrulandı: sağ çapraz fotoğrafta burun x=0,74 (sağda), yaw +41°.
- MediaPipe gerçek 90° profilde yaw'ı ~61–64° ölçüyor (doyuyor) ya da hiç yüz bulmuyor → profil eşiği 52°,
  video profil kovası |yaw| ≥ 56°. Önceki 78°+ kovası hiç dolmuyordu.
- Dosya adları görünüm içermiyor → otomatik atama: yaw ile ön/±45/±90; yüz bulunamazsa segmentasyonla
  (yüz derisi saça göre hangi taraftaysa burun o tarafa bakar). 10/10 fotoğraf doğru atandı.
- Video: iki kişide de 6 net kare, ~1 s; kapsanan yaw −61…+67.

## Arayüz (5 Aralık)
- Makinede Node.js yok → Vite yerine derlemesiz ES modülleri + import map; three 0.187.0 (MIT) `frontend/vendor/three`'e
  kopyalandı, sha512 doğrulandı. FastAPI `frontend/`'i `/` altında sunar; tek süreç, tek port, yalnız 127.0.0.1.
- Araçlar tarayıcıda FLAME köşe indeksinde uygulanır (GLB köşeleri `glb_to_flame` ile eşlenir), normaller FLAME
  üçgenlerinden → UV dikişlerinde kırık yok. Python `apply_tools` ile aynı sıra (doğrusal, sonra dönüş).
  Tarayıcıda ölçülen: tüm mm araçları birebir (ör. +2,000 mm), uç kalkıklığı +15° → 15,00°.
- Perde: iki sahne aynı kamera ve TAM ekran projeksiyonla çizilir, yalnız makas bölgesi farklı (ilk denemede
  viewport daraltılmıştı → öncesi görüntüsü sıkışıyordu).
- Ölçüm çizgileri meta.measure köşelerine bağlı (araçlarla birlikte hareket eder): burun uzunluğu, uç çıkıklığı,
  nazofrontal/nazolabial açı, kanat ve uç genişliği; kamera açısına göre uygun olanlar gösterilir.
- PDF harici kütüphanesiz: tek sayfa A4 yatay, JPEG doğrudan (DCTDecode) gömülür; xref ofsetleri doğrulandı.
- Süre sayacı (F18): "3D modeli oluştur" tıklamasından düzenlenebilir modelin ekrana gelmesine kadar.

## VGGT gerçek fotoğraflarla (5 Aralık)
- İndirme tamamlandı (5 026 874 952 bayt). `tools/test_vggt.py`: yükleme 15–25 s (sunucu açılışında bir kez),
  5 kare çıkarım 1,3 s, tepe VRAM 4,0 GB (bf16 ağırlık). fp32 ağırlık + bf16 autocast tepe 8,1 GB → 8 GB kartta olmaz.
- Güven çok düşüktü (medyan 1,00 = en düşük; fp32'de de aynı → bf16 suçlu değil). Neden: kafa dönüyor, arka plan
  sabit → katı sahne değil. Arka plan segmentasyonla beyaza boyanınca ön plan güven medyanı 1,0 → 1,4–1,9.
  Akışa eklendi (`run._white_bg`). VGGT yine kalite kapısından geçmezse otomatik atlanır.

## Odak uzaklığı (EXIF) — jüri sorusu "kamera iç parametreleri?"
- WhatsApp fotoğraflarında EXIF yok (10/10). EXIF varsa 35 mm eşdeğer odak kullanılır (köşegen eşdeğerliği).
  Yoksa 26 mm (telefon ana kamerası) varsayımı; fotoğraflar ortak odak, video kareleri ayrı ortak odak.
- Denendi/bırakıldı: odağı landmarklardan serbest kestirmek. Sentetikte gerçek 32,5 mm, 26 mm'den başlayınca
  kestirim 23,4 mm'ye kaçtı (yanlış yön; odak–uzaklık–şekil belirsizliği, 1,5 px gürültü). Sıkı önsele dönüldü.
- Duyarlılık: odak %25 yanlışken burun hatası 0,98 mm (doğru odakta 0,95 mm) → burun benzerliğini bozmuyor.

## Otomatik doğrulama (`pipeline/validate.py`, her çalıştırmada)
Her girdi açısından tahmini kamerayla render → `sessions/<kişi>/<zaman>/validation/<görünüm>.jpg`
(fotoğraf | render | bindirme: yeşil = foto siluet/noktalar, kırmızı = model) + `metrics.json`.
Metrik tanımları: landmark RMS (1000 px genişliğe normalize), burun noktaları RMS, kaş–çene bandında siluet IoU,
profilde burun ön kenarı satır bazında sapma (burun derinliğinde mm), yüz bölgesinde SSIM. Süre ~1,1 s / 5 görünüm.

Sentetik temel ölçüm (sahte FLAME, gerçek veri DEĞİL — gerçek FLAME gelince bu tablo gerçek kişilerle tekrarlanacak):

| Metrik | Hedef | Sentetik | Not |
|---|---|---|---|
| Landmark RMS (px@1000 gen.) | < 2 | 2,35 (en kötü 3,02 sol 45°) | gürültü 1,5 px eklenmiş |
| Burun noktaları RMS | < 1,5 | 1,38 (en kötü 1,61) | |
| Siluet IoU | > 0,95 | 0,934 (0,903–0,963) | sahte kafa arkası gözlenmiyor |
| Profil burun konturu | < 1,5 mm | 2,27 (sağ 3,94 / sol 0,59) | sağ–sol farkı incelenecek |
| Yüz SSIM | belirlenecek | 0,92 (sağ profil 0,73) | |

## Gerçek FLAME + gerçek kişiler (5 Aralık, ~17:00–17:40)
- FLAME 2023 Open: 5023 köşe, 9976 üçgen, 300 şekil + 100 ifade; maskeler 14 bölge; MediaPipe embedding 105 nokta.
  Pakette UV yok → kendi açılımımız (`tools/make_uv.py`): ilk xatlas denemesinde yüz 15 parçaya bölündü ve dikiş
  BURUN SIRTI ORTASINDAN geçti → yüz için kendi LSCM kodumuz (tek parça); 2 ters üçgen (göz/dudak kıvrımı) +
  komşuları (32 üçgen) yüz parçasından çıkarıldı. Örtüşme yok, yüz atlasın %58'i.
- Gerçek akışta sahte/elipsoid FLAME yedeği kaldırıldı (yalnız otomatik testte, ayrı klasörde).

Doğrulama metrikleri (ortalama; landmark px@1000 genişlik, kontur = profil burun ön kenarı):

| Sürüm | Kişi | Süre | Landmark RMS (foto ön/±45) | Burun lmk RMS | Siluet IoU | Profil burun konturu (foto sağ/sol) |
|---|---|---|---|---|---|---|
| A ilk | Kişi 1 | 37,3 s | 4,32 / 4,42 / 4,17 | 6,58 | 0,893 | 2,80 / 4,80 mm |
| A ilk | Kişi 2 | 36,8 s | 3,35 / 4,45 / 5,56 | 10,91 | 0,891 (sağ profil 0,62) | 2,23 / 1,12 mm |
| B +profil fotoda nokta yok, video ≥55° siluet | K1 / K2 | 35,6 / 32,0 s | — | — | 0,893 / 0,904 | K1 0,61 / 5,72; K2 1,65 / 1,07 |
| C +açı ızgara araması, ön kontur | K1 / K2 | 37,4 / 36,7 s | — | — | 0,891 / 0,888 | K1 5,53 / 17,72; K2 2,77 / 1,25 → **REDDEDİLDİ** |
| **D (kabul)** profil fotoda nokta yok, video noktalı | Kişi 1 | 43,6 s | 4,32 / 4,42 / 4,17 | 6,59 | 0,893 | 2,84 / 4,93 mm |
| **D (kabul)** | Kişi 2 | 41,0 s | 3,19 / 4,06 / 5,40 | 9,13 | 0,909 (sağ profil 0,76) | **1,10 / 1,26 mm** |

- B'de video ≥55° kareleri 85° varsayımıyla siluete alındı: Kişi 2 video konturu 1,7 → 5,9 mm kötüleşti (bu kareler
  gerçekte ~70–75°). C: sakal ve alna düşen saç fotoğraf ön konturunu bozdu, ızgara araması yanlış açıya kilitlendi.
- Landmark RMS ortalamasını ~65° video kareleri (MediaPipe doyması, 21–26 px) şişiriyor; fotoğraflar 3,2–5,6 px.
- Açık sorunlar: Kişi 1 sol profil 4,9 mm (fotoğraf tam profil değil ~75°, baş öne eğik); tepe VRAM 7,57 GB
  (reserved; VGGT 11 kare); fotoğraf landmark RMS hedef 2 px'in üstünde (3–5,6).

## Süre ölçümleri
- Sentetik Kişi (5 foto, RTX 5070): fit 5,9 s · burun 0,8 s · doku 6,6 s · GLB 0,2 s · toplam ~14 s
  (pipeline yükleme + warm-up ~11 s, sunucu açılışında bir kez).
`tools/bench/timings.csv` — her işin aşama süreleri.

## Doku v2 (GPU, 5 Ara 18:18)
- torch/GPU pişirme: orijinal çözünürlükte grid_sample, cos<0,3 dışlanır, maske 24 px aşındırılır (yaka sızması/beyaz boyun çizgisi gitti).
- Harmanlama: Laplacian piramidi (6 bant). Yüz/boyun yumuşak W²; kulak + saç derisi + kulağın 25 mm çevresi tek en iyi görüntü, derinlik toleransı 1,5 mm (hayalet kulak). Diğer bölgeler 4 mm (1,5 mm boyunda üçgen yamalar bıraktı).
- Denenen/bırakılan: her yerde tek kazanan → foto SSIM 0,644→0,541 (görüntüler arası kayma); geri alındı.
- Video karelerine yerel renk düzeltmesi (48² fark haritası; Kişi 1 boynundaki koyu video0 yaması).
- Boşluk dolgusu: saç derisinde saç medyanı, diğer bölgelerde ten medyanı.
- Doku süresi 10,1 → 3–5 s; tepe VRAM 5,25 GB (ilk sürüm 8,2 GB idi → fp16 + kanal kanal).
- SSIM: foto açıları ±0,01 (değişmedi); video kareleri −0,03/−0,05. Bunun sebebi video renginin bilerek fotoğrafa çekilmesi.

## Benzerlik, ölçüm, hız (5 Ara 19:50)
| Değişiklik | Kişi 1 | Kişi 2 | Karar |
|---|---|---|---|
| Video >60° kareler: landmark yalnız kamerayı taşır (şekil gradyanı kesik), burun ince ayarında yalnız siluet | foto RMS 4.33/4.41/4.19 → 4.23/4.46/4.12 | 3.19/4.01/5.40 → 3.18/3.83/5.13 | kabul |
| Saç hacmi (hair.py): yalnız scalp, normal boyunca −15/+30 mm, ten+saç siluetine, Laplacian; yüz/burun/kulak sabit | baş IoU ort 0.773 → 0.810 (ön 0.756 → 0.818; profiller −0.01) | 0.822 → 0.859 (ön 0.837 → 0.890; profiller −0.005/−0.014) | kabul; profil 0.94 hedefine ulaşılamadı: profil kamerasının ölçeği yalnız yüzden geliyor, ön görünümle çelişiyor |
| Profil kamerası: A = tüm orta çizgi, B = alın–burun–üst dudak bandı (+0,3 tüm çizgi); B yalnız bantta daha iyi ve tüm çizgide ≤1,5×A ise | kontur sağ/sol 2.0/4.1 → 1.45/1.12 mm | 1.38/1.07 → 0.60/1.06 mm | kabul (yalnız bant: Kişi 2 sol 14 mm, yerel minimum → reddedildi) |
| Fit tüm görünümlerde tek tensör (Adam eleman bazlı → aynı sonuç) | fit 14–20 s → 3,9 s | aynı | kabul; erken durdurma gerekmedi (yakınsama riski) |

Toplam (yükleme → model): Kişi 1 20,6 s, Kişi 2 19,2 s. Aşamalar (Kişi 1): views 1,2 · fit 3,9 · vggt 1,8 · nose 1,5 · hair 1,0 · texture 5,2 · validate 4,4 · export 0,2 s. Tepe VRAM 5,47 GB (VGGT).
MediaPipe paralelleştirme yapılmadı: views aşaması toplam 1,2 s (kazanç < 1 s). Warm-up sunucu açılışında zaten var.

### Ölçüm açıları (nose/profile.py, tools/profile_angles.py)
Eski tanım: nazofrontal ~151, nazolabial ~145 (nasion sığ; nazolabialde columella yerine burun ucu kullanılıyordu).
Yeni kural (model ve fotoğraf siluetinde aynı): her yükseklikte en ön nokta → profil eğrisi.
- Pronasale: uç platosunun ortası.
- Nasion: glabella–pronasale doğrusunun en gerisi.
- Glabella: nasionun 6–16 mm üstünde en ön nokta.
- Subnasale: uç–(ucun 30 mm altı) doğrusunun en gerisi.
- Labrale superius: subnasalenin 8–18 mm altında en ön nokta.
- Columella: subnasaleden çizilen alt teğet.
Fotoğraf: siluet kenarı kayıtlı kamerayla modelin orta düzlemine geri izdüşürülür (mm). Ten maskesi kullanılır; kişi maskesinde Kişi 1 sağ profilde alın önündeki saç NF'yi 99° yapıyor.

| | foto sol / sağ (ort.) | model 3D (arayüz) | fark |
|---|---|---|---|
| Kişi 1 NF | 143.6 / 142.9 (143.3) | 148.4 | 5.1° |
| Kişi 1 NL | 111.9 / 116.2 (114.0) | 113.8 | 0.3° |
| Kişi 2 NF | 140.7 / 139.5 (140.1) | 150.5 | 10.4° |
| Kişi 2 NL | 126.4 / 111.5 (119.0) | 124.0 | 5.1° |

- Gerçek kişilerin NF'si fotoğrafta ~140–144°: klinik "normal" 115–135 dışında, ama ölçüm hatası değil.
- Aynı kişinin iki profil fotoğrafı NL'de 15°'ye kadar ayrışıyor (baş eğimi, mimik, tam 90° olmayan açı); fotoğraf ölçümünün kendi belirsizliği ±5°'den büyük.
- Kişi 2 NF 10°: modelde nasion fotoğraftan sığ. Burun ince ayarı yalnız burun maskesini oynatıyor, nasion derinliği FLAME şeklinden geliyor. Sınır olarak sunumda söylenecek.
- Silüet tabanlı 3D ölçüm (orta çizgi ±15 mm) denendi: göz kapakları/kaşlar profil eğrisine giriyor (NF 74–94) → bırakıldı.

## Nasion bölgesi burun ince ayarına (5 Ara 20:02) — REDDEDİLDİ
Burun kökünün 16 mm çevresi (göz bölgeleri ve göz küreleri sabit, |x| < 10 mm) 0,5 ağırlıkla serbest bırakıldı.
- Kişi 1: profil konturu 1,45/1,12 → 4,38/6,63 mm (bozuldu).
- Kişi 2: NF farkı 10,4° → 11,1° (düşmedi).
Geri alındı (`BURUN3D_RADIX=1` ile açılabilir).
**Sunumda sınır olarak:** nasion derinliği FLAME şekil uzayından geliyor; Kişi 2'de nazofrontal açı fotoğraftan ~10° geniş ölçülüyor. Nazolabial ve burun konturu ±1–2 mm içinde.


## Fotoğraf üzerinde simülasyon (5 Aralık akşam)
- Amaç: jüri ve hasta sonucu "kendi fotoğrafında" görsün; 3D render ne kadar iyi olursa olsun fotoğraf kadar gerçekçi değil.
- Yöntem (geri eşleme): düzenlenmiş mesh fotoğraf kamerasıyla (fit'ten gelen R, t, f; hizalanmış uzay) çizilir,
  her parça ORİJİNAL köşe konumunun izdüşümünden fotoğrafı örnekler. Hareket < 0,05 px olan yüzey hiç dokunulmaz,
  > 0,6 px tamamen geri örnekleme, arası yumuşak. Önce orijinal yüzeyin "hareket eden" kapsaması (ayrı geçiş, derinlikli):
  orijinalde hareketli yüzeyin önde olduğu ama düzenlenmişte kapsanmayan pikseller = açılan alan → doldurulmuş arka plan.
- Doğrulama (sentetik): düzenleme yokken çıktı fotoğrafla **0 piksel** farklı; uç +4, kemer +2, uzunluk +5 → %0,22 piksel değişti.
- Gölgeleme: normal değişimine göre oran (kamera yönünden ışık), katsayı 0,4; sınır 0,85–1,18 (0,7 / 1,35 sırtta
  parlak çizgi yapıyordu).
- Doldurma: önce OpenCV Telea; LaMa (Apache 2.0) eklendi — burun kırpımında ≤768 px, Mac M4 MPS'te ~0,25 s/görünüm.
- Gerçek kişilerde (Kişi 1–3, 21:00–22:00) bulunan kusurlar ve düzeltmeler:
  - **Hayalet kenar** (küçültmede eski burnun kenarı yarı saydam kalıyordu): model dışı akış alanı push-pull ile yayılır
    (HalfFloat akış RT + mipmap). Akış zayıfladığı yerde düz fotoğrafa değil "açılan alan" dolgusuna düşülür. Eski
    burun maskesi 8 ve 16 px ölçekte genişletilir (gerçek burun model silüetinden 10–20 px taşabiliyor, uç altı).
  - **Uç altında beyaz şerit**: kişi maskesinin 1–3 px duvar şeridi uç kalkınca geriliyordu → maske ~3 px aşındırıldı,
    model silüeti duvara düşerse örnek içeriye (normalin tersine) kaydırılır.
  - **Sırtta soluk şerit** (büyütmede): yeni kaplanan pikselde fotoğraf arka plandır, artık model rengi tam kullanılır
    (orijinal kapsama O geçişinin g kanalında).
  - **Sırt daraltmada gri orta çizgi**: piksel altı kayma sürekli yüzey gerilmesidir; dolgu yalnız belirgin kaymada
    (> ~1–2 px, O geçişinin b kanalı) kullanılır.
  - **45°'de koyu kama**: LaMa maskesi gözlere taşıp kirpiği siliyordu → maske yalnız araçların belirgin oynattığı
    köşelerden (kuyruk hariç, `strong_region`) ve görünen göz+kirpik çıkarılarak (MediaPipe göz halkaları).
  - Sıfır düzenleme farkı: gerçek fotoğraflarda 5–10 piksel (1600 px görüntüde, JPEG/yuvarlama).
- **Güvenilirlik kapısı**: burun çevresinde model dış silüeti ile kişi maskesi kenarı arası ortalama uzaklık (chamfer)
  ölçülür (`align_px`); > 5 px ise o fotoğraf "fotoğraf üzerinde" modunda gösterilmez (kamera/yaw hatası, model burnu
  gerçek burnun yanında çizilirdi). Kişi 1: 4/5 fotoğraf, Kişi 2: 3/5, Kişi 3: 2/5 (profilleri tam profil değil, fit
  kamerası ~60 px kayık). Ön görünüm her zaman var.
  - Denenip bırakılan: silüet chamfer'ı en küçükleyen 2B kayma/ölçek araması — burun kenarı boyunca kayıp yanlış
    eşleşmeye gidiyordu (Kişi 3'te 18–20 px dikey kayma). Model içi bant genişletme (45° sırt kenarı) — önde burun
    yanlarını dolguyla değiştirip koyu kontur yaptı; "burun değil" ayrımı da işe yaramadı (bant uzak yan duvarın kendisi).
- Kalan sınır: 45°'de büyük kemer düzeltmesinde (−3 mm) gerçek sırt kenarı modelinkinden birkaç px kayıksa ince bir
  kenar izi kalır. Hata ayıklama: `burun3d.photoSim.comp.uniforms.uDbg.value = 1` (R=açılan, G=model kapsama,
  B=model içi), 2 (akış ağırlığı), 3 (dolgu).

## 3D model görünüm düzeltmeleri (5 Ara gece)
Kullanıcı ekran görüntüsü: kafa üstü ten rengi, kafa arkası yamalı, çift kulak, boyun/omuz düz ve dikişli.
Araç: `python tools/render_session.py sessions/<kisi>/<zaman> [--labels]` → 6 açı (ön, ±90, arka, üst, 45) tek PNG.
- Neden: FLAME `scalp` maskesi enseye ve boyun arkasına kadar iniyor; görülmeyen her şey tek "scalp medyanı" (tenle
  karışık açık kahve) ile doluyordu → boyun arkası kahverengi, kafa üstü düz.
- Saç rengi artık segmentasyonun SAÇ sınıfından (texel başına görünür görüntülerin ağırlıklı saç oranı `hairp`).
  Ortalama kullanılıyor (medyan parlak telleri atıp neredeyse siyah veriyordu: Kişi 1 16,16,18 → 24,26,30).
- Nerede saç: `texture.hair_prior` — scalp köşelerinde kulak yüksekliğinin %20→%50'si arası yumuşak geçiş
  (altı ten: ense/boyun arkası). Yüz/kulak/burun hep 0.
- Görülmeyen saçta desen: gözlenen saçın en temiz kare yaması (yalnız saç derisi; kaşlar segmentasyonda "saç"),
  yüksek frekansı, Hann pencereli rastgele kaydırılmış kopyalarla döşenir. Denenip bırakılan: aynalı döşeme
  (kaleydoskop izi), 90° döndürme (kafes), ayna (X deseni). Yamadaki saç olmayan pikseller (kulak deliği) maskeli.
- Boyun/omuz boşluğu: yüz medyanı yerine BOYUN medyanı (yüz daha kırmızı; omuz halkası pembeydi).
- Saç bölgesinde zayıf görülen + saç sayılmayan texeller boşluk sayılır; saç bölgesinde yeşil/mavi/doygun kırmızı
  örnek o görüntüden alınmaz (arka plan sızması).
- Her kulak TEK fotoğraftan (o kulağı toplamda en çok gören, pratikte ±90): kulak içinde 45/90 parça parça
  değişip çift kontur yapıyordu. Denenip bırakılan: kulak önü halkayı 45'lik fotolardan almak (45'te de foto kulağı
  yanağa düşüyor, daha kötü). Kalan: model kulağı fotoğraftakinden küçük/geride → profilde yanakta ince kulak izi.
- Kişi 3 "sağ profil" aslında ~70° (MediaPipe 54,3° ölçüyor; gerçek profilde ~61°'de doyar). Profil noktaları artık
  yalnız |yaw| ≥ 58 ise atılıyor (`PROFILE_SAT_YAW`): Kişi 3 right90 siluet IoU 0,73 → 0,93, kafa IoU 0,60 → 0,85;
  duvar rengi kafaya boyanmıyor. VGGT RMS 5,1 → 3,75 mm (kapı 3,5).
- Süre: doku +~0,5 s; Kişi 1 toplam 28,6 s (Mac).

## Burun sırtı (kemer) profile sadakati (6 Ara sabah)
Sorun: önden benzer, yandan model burun sırtını düzleştiriyordu. Burun ince ayarında kenar-Laplacian düzenlemesi profil
siluet teriminden ~40 kat ağır basıyordu (siluet ağırlığı 2000). Siluet ağırlığı 20000'e çıkarıldı; Laplacian, simetri,
landmark ağırlıkları ve burun maskesi aynı (yalnız burun köşeleri oynar, kafanın geri kalanı değişmez).

| Kişi | profil burun konturu (mm) önce → sonra | siluet IoU | yüz SSIM |
|---|---|---|---|
| Kişi 1 | 1,53 → 0,75 | 0,945 → 0,946 | 0,727 → 0,733 |
| Kişi 2 | 1,10 → 0,81 | aynı | aynı |
| Kişi 3 | 1,07 → 0,63 | aynı | aynı |
| k / m | 3,58 / 3,07 → 1,68 | aynı | aynı |
| kisi4 | 1,90 → 2,11 | — | — |

- 45° fotoğraflarda burun landmark hatası biraz arttı (ör. m 2,3 → 4,1 px / 1000): MediaPipe'ın sırt noktaları ortalama burna
  yakın; model artık gerçek siluete uyuyor. Ön görünüm landmark hatası neredeyse aynı (1,05 → 1,30).
- kisi4'te iki profil fotoğrafı çelişiyor (sol profilde nasion bölgesi 3–4 mm önde, burun maskesi dışında); toplamda değişim küçük.
- Denendi: Laplacian 0,15 (fark yok denecek kadar küçük, pürüz riski) ve siluet 60000 (6 mm emniyet sınırına dayanıyor) → bırakıldı.

## Yan taraf kararması — fotoğraflar arası renk eşitleme sınırı (6 Ara 10:30)
Kişi başını çevirirken ışık yönü değişiyor: ön fotoğrafta gölgede kalan yanak, örtüşme bölgesinde yan fotoğrafı
bütünüyle karartıyordu (m-4: sol fotoğraflar −40…−64, sağlar +20…+50 seviye kaydırıldı; fotoğrafların kendi
parlaklığı L 158–168 ile neredeyse aynı). Fotoğraflar için kanal kayması ±12, kazanç 0,85–1,15 ile sınırlandı
(video kareleri hariç; onların pozlaması gerçekten farklı ve yerel düzeltmeleri var). Kişi 1'de fark görünmez
(kayma zaten ~14), Kişi 2 ve m-4'te sol taraf doğal aydınlıkta.

## Burun deliği ağzı çevresindeki siyah lekeler (6 Ara 10:45)
Ön fotoğraftaki gerçek delik gölgesi, model deliği biraz farklı yerde olduğu için kolumella yanlarına ve kanat altına
siyah leke olarak düşüyordu. Delik ağzının 6 mm çevresindeki burun derisinde (yalnız burun maskesi: bıyık korunur)
çevre ten renginden belirgin koyu texeller, yakın çevredeki aydınlık ten rengiyle değiştirilir; sonra delik içi gölgesi
uygulanır. Yalnız doku; geometri aynı.
