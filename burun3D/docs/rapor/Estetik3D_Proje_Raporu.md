# Estetik3D — Proje Raporu

**Fotoğraftan kişiye özgü 3D burun simülasyonu**

Marmara Bölgesi Yapay Zekâ Hackathonu · Pro Sicht iş birliği · 5–6 Aralık 2026

**Ekip:** Mehmet Salih Tüysüz · Kadir Duyan · Bartu Dönmez

**Kaynak kod:** https://github.com/m-salihtysz/3D-ESTETIK (sürüm etiketi `v1.0`)

---

## 1. Özet

Estetik3D, telefonla çekilmiş üç fotoğraftan (ön, sağ çapraz, sol çapraz; isteğe bağlı ±90° profil ve kısa video)
kişinin kendisi gibi görünen, **kendi ten dokusu giydirilmiş 3D kafa** üretir. Burun 12 araçla **milimetre ve derece**
cinsinden düzenlenir; sonuç 6 standart görünümde öncesiyle yan yana ve perdeyle karşılaştırılır, dokulu GLB,
değişiklik JSON'u ve PNG/PDF pafta olarak dışa aktarılır.

- Zorunlu gereksinimlerin tamamı (F1–F12) ve isteğe bağlı gereksinimlerin tamamı (F13–F19) uygulamada var.
- Yüklemeden düzenlenebilir modele süre geliştirme setinde **~46 saniye** (Apple M4, video dahil).
- Burun kişiye özgüdür: profil burun konturunda modelle fotoğraf arasındaki fark geliştirme kişilerinde **0,63–0,82 mm**.
- Kaydırıcı değeri modelde birebir uygulanır: sırt kemeri −4 mm ayarında en büyük köşe kayması **4,00 mm**.
- Tamamen yerel çalışır; ücretli ya da kapalı 3D servisi yoktur, fotoğraflar bilgisayardan çıkmaz.

## 2. Problem ve yaklaşım

Burun estetiği düşünen kişi sonucu ameliyattan önce göremez; 2D rötuş profili, hacmi ve alttan görünümü göstermez,
3D tarama ise klinikte özel donanım ister. Hedefimiz bu boşluğu telefon fotoğrafıyla kapatmaktı.

Tek fotoğraftan şekil tahmin eden ağlar burnu ortalamaya çekiyor; genel görselden 3D üreten modeller ise ayrıntı
uyduruyor. Bu yüzden **sabit topolojili, metrik bir kafa şablonu (FLAME 2023 Open)** seçtik: şablonu bütün açılardaki
yüz noktalarına birlikte oturtup yalnız burun bölgesini fotoğraf silüetine göre serbest bırakıyoruz. Sabit topoloji
sayesinde 12 burun aracı her kişide aynı köşelere bağlıdır ve milimetre değeri her kişide aynı anlamı taşır.

## 3. Mimari

```
Tarayıcı (frontend/, three.js)              FastAPI (backend/, yalnız 127.0.0.1)
 yükleme · 3D görüntüleyici · 12 araç  ── fotoğraflar ──▶  iş kuyruğu (GPU'da sırayla)
 ölçüm · fark haritası · pafta · ZIP   ◀── GLB + meta ───  pipeline/run.py (aşamalar)
```

| # | Aşama | Kullanılan model / yöntem | Ne yapar |
|---|---|---|---|
| 1 | Kalite kontrol | MediaPipe Face Landmarker (478 nokta) | Yaw/pitch, bulanıklık, ışık, kadraj, ifade; fotoğrafları açılara otomatik dağıtır; Türkçe uyarı ve "Yine de devam et" |
| 2 | Video | Kendi kare seçicimiz | Her 3. karede keskinlik + açı; ±90° ve ara açılardan en net 4–6 kare |
| 3 | Segmentasyon | Selfie Multiclass, BiSeNet | Saç / ten / arka plan ve kulak dahil 19 yüz bölgesi |
| 4 | Kaba oturtma | FLAME 2023 Open | Şekil, ifade ve tüm kamera pozları çok açılı nokta kaybıyla birlikte optimize edilir |
| 5 | Burun ince ayarı | Kendi optimizasyonumuz | Yalnız FLAME burun maskesi köşeleri; burun noktaları + ±45°/±90° profil silüeti, Laplacian düzenleme |
| 6 | Güçlendirici (isteğe bağlı) | VGGT-1B | Kodda var ama devre dışı: demo makinesinde ağırlık dosyası yok, gerçek fotoğraflarda da kalite kapısını geçemiyordu. Akış onsuz çalışır; sonuçlara katkısı yok |
| 7 | Kulak, saç | BiSeNet kulak maskesi, kendi saç modelimiz | Kulak konumu, saç rengi ve hacmi |
| 8 | Hizalama | — | Göz çizgisi yatay, yüz orta çizgisi dikey |
| 9 | Doku | Kendi UV açılımımız, GPU izdüşüm | Görünürlük, açıya göre ağırlık, renk eşitleme, 6 bantlı harmanlama |
| 10 | Çıktı | — | Dokulu GLB + `meta.json`, pafta, otomatik doğrulama görselleri |
| 11 | Fotoğraf üzerinde | LaMa | Düzenlenen burnu kişinin kendi fotoğrafının kamerasından çizer |

## 4. Kendi eklediklerimiz

Hazır modeller (MediaPipe, FLAME, BiSeNet, LaMa) yalnız yapı taşıdır; yarışma süresince yazdığımız çekirdek şunlardır:

- **Kişiye özgü burun:** burun maskesindeki köşeler şablondan bağımsız kayar; kayıp burun noktaları ve profil
  silüetidir. Silüet ağırlığını düzenleme terimine göre dengeleyerek burun sırtının kemerini profil fotoğrafına sadık
  tuttuk (profil konturu Kişi 1'de 1,53 → 0,75 mm).
- **Profil kamerası:** profil fotoğrafında yüz noktası bulunmadığında kamera burun dışı orta çizgiden (alın, dudak,
  çene) bulunur; burun kamerayı kendine çekmez.
- **Kendi UV açılımımız:** FLAME paketinde UV yok, FLAME'in doku uzayı ticari değil. Yüz için kendi LSCM kodumuzla
  tek parça (burun sırtı kesilmez), diğer bölgeler xatlas; 4096 dokuda yüzde ~10,7 texel/mm.
- **Doku birleştirme:** fotoğraflar arası renk eşitleme sınırlı tutulur (ışık yönü değişince yanak kararmaz); kulak
  ve saç tek en iyi görüntüden (hayalet kulak olmaz); burun deliği ağzına ortam gölgesi; görülmeyen saç kişinin kendi
  saç deseniyle tamamlanır.
- **12 araç:** her araç FLAME topolojisinde tanımlı bir bölgeyi yumuşak geçişle değiştirir; simetrik araçlar ayna
  eşleriyle ortalanır (eğrilik hariç). Araçlar tarayıcıda köşe tamponunda gerçek zamanlı uygulanır.
- **Otomatik doğrulama:** her çalıştırmada model her fotoğrafın kamerasıyla çizilir ve fotoğrafla karşılaştırılır
  (yüz noktası hatası, silüet örtüşmesi, profil burun konturu mm, SSIM).

Model eğitmedik; test sırasında kişiye özel eğitim de yoktur. Kişiye özgü olan, her kişi için saniyeler süren
optimizasyondur (şekil, kamera pozları, burun köşeleri).

## 5. Burun araçları ve ölçek doğrulaması

| Araç | Görünüm | Aralık | | Araç (ek) | Görünüm | Aralık |
|---|---|---|---|---|---|---|
| Sırt kemeri | Profil | −4 / +2 mm | | Kök | Profil | ±3 mm |
| Uç çıkıklığı | Profil, alt | ±4 mm | | Uzunluk | Profil | ±5 mm |
| Uç kalkıklığı | Profil | ±15° | | Delikler arası köprü | Profil, alt | ±3 mm |
| Uç genişliği | Ön, alt | −3 / +1 mm | | Kanat açıklığı | Alt, ön | ±2 mm |
| Kanat tabanı genişliği | Ön, alt | −4 / +2 mm | | Eğrilik düzeltme | Ön | %0–100 |
| Sırt genişliği | Ön | ±2 mm | | Uç üstü çukurluğu | Profil, çapraz | ±2 mm |

- **Birim tanımı:** kaydırıcı değeri, bölgedeki en büyük köşe yer değiştirmesidir; genişlik araçlarında iki ayna-eş
  referans köşe arası mesafenin değişimi, uç kalkıklığında uç noktasının subnasale etrafındaki dönüş açısıdır.
- **Doğrulama:** `tools/test_step3.py` her aracı ölçer, hepsi ±%2 içinde (32/32 test geçiyor). Tarayıcıda ölçülen:
  mm araçları birebir (ör. +2,000 mm), uç kalkıklığı +15° → 15,00°. Simetrik araçlarda sol/sağ ±1,00 mm.
- `tools/test_tool_ranges.py`: araç aralıklarının uçlarında bile üçgen katlanması ya da yırtılma yok.
- Araç seçilince kamera referans görünüme yumuşakça döner; geri al (Ctrl+Z) ve sıfırla var.

## 6. Karşılaştırma ve dışa aktarma

- 6 sabit kamera: ön 0°, sağ/sol 45°, sağ/sol profil 90°, alt; öncesi ve sonrası aynı kamerayla çizilir.
- Yan yana ve sürüklenebilir perde; ölçüm çizgileri (alın–burun açısı, burun–dudak açısı, uç çıkıklığı, burun uzunluğu,
  kanat ve uç genişliği, orta çizgiden sapma, delikler arası köprü); mm ölçekli renkli fark haritası.
- 6 görünümlü tek sayfa PNG/PDF pafta.
- **Teslim paketi (ZIP):** düzenlenmemiş dokulu GLB, düzenlenmiş GLB, `changes.json`, pafta PDF ve PNG.
- "Fotoğraf üzerinde" görünümü: düzenleme kişinin kendi fotoğrafına uygulanır; modelin fotoğrafa tam oturmadığı
  açılarda uyarı verilir, kullanıcı yine de görmeyi seçebilir.

## 7. Sonuçlar

### 7.1 Benzerlik (geliştirme seti, otomatik doğrulama)

| Kişi | Profil burun konturu farkı | Yüz silüeti örtüşmesi (IoU) |
|---|---|---|
| Kişi 1 | 0,75 mm | 0,946 |
| Kişi 2 | 0,81 mm | — |
| Kişi 3 | 0,63 mm | — |
| Gönüllü (sunumdaki karşılaştırma) | 0,82 mm | 0,938 |

Jüri puanlaması gözle yapılır; bu ölçümleri kendi kalite kontrolümüz için kullandık.

### 7.2 Süre (yüklemeden düzenlenebilir modele, Apple M4, fotoğraf + video)

| Kişi | Süre |
|---|---|
| Kişi 1 | 46 s |
| Kişi 2 | 43 s (kuyrukta bekleme hariç) |
| Kişi 3 | 46 s |

Kişi 1 aşama dağılımı: kalite kontrol 0,8 · video 6,7 · görünümler 0,7 · oturtma 11,8 · burun 0,7 · saç 0,7 ·
**doku 19,2** · doğrulama 2,6 · GLB 2,5 · pafta 1,2 s. En uzun adım doku çıkarmadır (toplamın yaklaşık yarısı).
Modeller sunucu açılışında bir kez yüklenir ve ısıtılır; bu süre kişi başına süreye girmez.

### 7.3 Gizli test seti

Gizli setteki kişilerin süreleri test üretiminin ekran kaydından okunur; modeller (GLB + `changes.json`) ve ekran kaydı
hackathon.prosicht.com'a ayrıca yüklenmiştir.

## 8. Denenen ve bırakılan yollar

| Denenen | Sonuç | Karar |
|---|---|---|
| Odak uzaklığını yüz noktalarından serbest kestirmek | Yanlış yöne kaçtı (32,5 mm yerine 23,4 mm) | EXIF, yoksa 26 mm önsel; odak %25 yanlışken burun hatası yalnız 0,03 mm artıyor |
| Profil açısını ızgara aramasıyla bulmak | Sakal ve alna düşen saç konturu bozdu, sol profil 17,7 mm | Reddedildi |
| Nasion bölgesini burun ince ayarına katmak | Profil konturu 1,45 → 4,38 mm bozuldu | Reddedildi |
| Dokuda her yerde tek kazanan görüntü | Yüz SSIM 0,644 → 0,541 | Geri alındı; çok bantlı harmanlama |
| xatlas ile yüz UV'si | Yüz 15 parçaya bölündü, dikiş burun sırtından geçti | Yüz için kendi LSCM kodumuz |
| VGGT nokta bulutu | Gerçek fotoğraflarda güven düşük (kafa dönüyor, arka plan sabit); arka planı beyaza boyamak da kapıyı geçirmedi | Akış onsuz çalışıyor; demo makinesinde kurulu değil |
| Siluet ağırlığı 60000 | 6 mm emniyet sınırına dayandı | 20000'de bırakıldı |

## 9. Donanım ve kurulum

| | Kullanılan |
|---|---|
| Ana makine | Apple M4 (MPS), 16 GB birleşik bellek |
| Yedek makine | ASUS TUF A16: Ryzen 9 8940HX, RTX 5070 Laptop 8 GB (CUDA, sm_120), 16 GB RAM |
| Çalıştığı yer | Kendi bilgisayarımız, tamamen yerel; internet ve bulut gerekmez |

Cihaz otomatik seçilir (CUDA → MPS → CPU). Kurulum: macOS'ta `bash setup_mac.sh`, Windows'ta `setup_env.ps1`;
çalıştırma `bash run.sh` → http://127.0.0.1:8000. Ayrıntı README'de.

## 10. Kullanılan modeller ve lisanslar

| Bileşen | Görev | Lisans | Ticari kullanım |
|---|---|---|---|
| MediaPipe Face Landmarker, Selfie Multiclass | Yüz noktaları, silüet | Apache 2.0 | Evet |
| FLAME 2023 Open | Kafa şablonu | CC-BY-4.0 | Evet (atıf) |
| FLAME maskeleri, MediaPipe nokta eşlemesi | Burun bölgesi, nokta eşleme | FLAME site lisansı | **Ayrıca kontrol edilmeli** |
| FLAME doku uzayı / albedo | — | Ticari değil | **Kullanılmıyor** |
| FaceXlib BiSeNet | Yüz bölütleme | MIT (kod); ağırlık kaynağa bağlı | Kaynağa bağlı |
| LaMa (big-lama) | Fotoğraf doldurma | Apache 2.0 | Evet |
| VGGT-1B ağırlıkları (isteğe bağlı, kurulu değil) | Nokta bulutu | **Ticari değil** | **Hayır** |
| three.js, xatlas | Görüntüleme, UV | MIT | Evet |
| PyTorch, OpenCV, NumPy, SciPy, FastAPI, trimesh | Altyapı | BSD / Apache / MIT | Evet |

UV açılımı bize aittir (`tools/make_uv.py`). Ücretli ya da kapalı 3D üretim/rekonstrüksiyon API'si kullanılmaz.

## 11. Kişisel veriler

- Sunucu yalnız `127.0.0.1` üzerinde dinler; fotoğraf, video ve üretilen modeller hiçbir dış sunucuya gönderilmez.
  ZIP teslim paketi de tarayıcıda oluşturulur.
- Oturum ve veri klasörleri (`sessions/`, `data/`) `.gitignore` ile repodan dışlanmıştır ve etkinlik sonunda silinir.
- Tarayıcı yalnız kişi adlarını ve kayıtlı model yollarını saklar; fotoğraf saklamaz.

## 12. Sınırlar

- Mutlak ölçek göz bebekleri arası ~63 mm varsayımıyla kalibre edilir; kişinin gerçek değeri farklıysa mm değerleri
  orantılı sapar.
- VGGT güçlendiricisi kullanılmıyor (Bölüm 3, aşama 6).
- Simülasyondur; tıbbi tanı ya da cerrahi sonuç garantisi vermez.

## 13. İleride eklenebilecekler

Aşağıdakiler projede **henüz yoktur**; daha fazla süremiz olsa ekleyeceklerimizdir.

1. **Yapay zekâ entegrasyonu:** yüzü analiz eden bir asistan.
2. **En uygun burun önerisi:** kişinin yüz oranlarına en uygun burnu bulup modele otomatik uygulamak. Bugün burun
   yalnız kullanıcının kaydırıcılarıyla değişir.
3. **Gerçek ölçek kalibrasyonu:** kart ya da cetvelle; bugün ölçek 63 mm varsayımına dayanır.

## 14. Jüri sorularına kısa cevaplar

1. **Hangi model hangi adımda?** Bölüm 3'teki tablo.
2. **Neden bu model?** Sabit topoloji ve metrik ölçek: araçlar her kişide aynı köşelere bağlı, mm her kişide aynı.
   Tek görüntüden tahmin eden ağlar ortalama burun veriyordu.
3. **Hazır modelin üstüne ne ekledik?** Bölüm 4.
4. **Burun nasıl kişiye özgü?** Burun köşeleri burun noktaları ve profil silüetine göre serbest kayar; profil
   konturu farkı 0,63–0,82 mm.
5. **mm doğruluğu nasıl kontrol edildi?** Araç değeri ile dışa aktarılan modeldeki köşe yer değiştirmesi
   karşılaştırılır; tüm araçlar ±%2 içinde, kemer −4 mm → 4,00 mm.
6. **Nerede yetersiz kaldık, daha fazla süre olsa?** Bölüm 12 ve 13.
7. **En çok süre nerede?** Doku çıkarma (~19 s); donanım Bölüm 9.
8. **Lisanslar ve yüz fotoğrafları?** Bölüm 10 ve 11.
