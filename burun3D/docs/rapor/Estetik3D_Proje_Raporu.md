# Estetik3D — Proje Raporu

**Fotoğraftan kişiye özgü 3D burun simülasyonu**

Marmara Bölgesi Yapay Zekâ Hackathonu · Pro Sicht iş birliği · 5–6 Aralık 2026

**Ekip:** Mehmet Salih Tüysüz · Kadir Duyan · Bartu Dönmez

**Kaynak kod:** https://github.com/m-salihtysz/3D-ESTETIK (sürüm etiketi `v1.0`)

---

## 1. Özet

Estetik3D, telefonla çekilmiş üç fotoğraftan (ön, sağ çapraz, sol çapraz; isteğe bağlı ±90° profil ve kısa video)
kişinin kendisi gibi görünen, **kendi ten dokusu giydirilmiş 3D kafa** üretir. Burun 12 araçla milimetre ve derece
cinsinden düzenlenir; sonuç 6 standart görünümde öncesiyle karşılaştırılır ve dokulu GLB, değişiklik JSON'u ve pafta
olarak dışa aktarılır. Sistem tamamen yerel çalışır; fotoğraflar bilgisayardan çıkmaz.

## 2. Problem ve yaklaşım

Burun estetiği düşünen kişi sonucu ameliyattan önce göremez: 2D rötuş profili ve alttan görünümü göstermez, 3D tarama
ise klinikte özel donanım ister.

Tek fotoğraftan şekil tahmin eden ağlar burnu ortalamaya çeker. Bu yüzden sabit topolojili, metrik bir kafa şablonu
(FLAME 2023 Open) seçtik: şablon bütün açılardaki yüz noktalarına birlikte oturtulur, ardından yalnız burun bölgesi
fotoğraf silüetine göre serbest bırakılır. Sabit topoloji sayesinde burun araçları her kişide aynı köşelere bağlıdır
ve milimetre değeri her kişide aynı anlamı taşır.

## 3. Mimari

```
Tarayıcı (frontend/, three.js)              FastAPI (backend/, yalnız 127.0.0.1)
 yükleme · 3D görüntüleyici · 12 araç  ── fotoğraflar ──▶  iş kuyruğu (GPU'da sırayla)
 ölçüm · fark haritası · pafta · ZIP   ◀── GLB + meta ───  pipeline/run.py (aşamalar)
```

| Aşama | Model / yöntem | Ne yapar |
|---|---|---|
| Kalite kontrol | MediaPipe Face Landmarker | Açı, bulanıklık, ışık, kadraj kontrolü; fotoğrafları açılara otomatik dağıtır, Türkçe uyarı verir |
| Video | Kendi kare seçicimiz | Videodan en net ve farklı açılı 4–6 kare |
| Segmentasyon | Selfie Multiclass, BiSeNet | Saç, ten, arka plan ve kulak bölgeleri |
| Kafa oturtma | FLAME 2023 Open | Şekil, ifade ve kamera pozları çok açılı nokta kaybıyla birlikte optimize edilir |
| Burun ince ayarı | Kendi optimizasyonumuz | Yalnız burun köşeleri; burun noktaları ve profil silüeti |
| Kulak, saç, hizalama | BiSeNet, kendi saç modelimiz | Kulak konumu, saç rengi ve hacmi; baş dik ve karşıya bakar |
| Doku | Kendi UV açılımımız | Fotoğraflar izdüşürülür, görünürlük ve açıya göre çok bantlı harmanlanır |
| Çıktı | — | Dokulu GLB, `meta.json`, pafta, doğrulama görselleri |
| Fotoğraf üzerinde | LaMa | Düzenlenen burnu kişinin kendi fotoğrafında gösterir |

Akışta isteğe bağlı bir VGGT nokta bulutu aşaması da var; demo makinesinde kurulu değildir ve sonuçlara katkısı yoktur.

## 4. Özgün katkılar

- **Kişiye özgü burun:** burun köşeleri şablondan bağımsız kayar ve profil fotoğrafının silüetine oturur; burun
  sırtının kemeri korunur.
- **Profil kamerası:** profil fotoğrafında yüz noktası bulunamadığında kamera alın, dudak ve çene çizgisinden bulunur.
- **UV açılımı:** FLAME'in doku uzayı ticari olmadığından kendi açılımımızı ürettik; yüz tek parça, burun sırtında
  dikiş yok.
- **Doku birleştirme:** fotoğraflar arası renk eşitleme, kulak ve saçta tek kaynak görüntü, burun deliği gölgesi ve
  görülmeyen saçın kişinin kendi saç deseniyle tamamlanması.
- **12 burun aracı:** yumuşak geçişli, simetrik (eğrilik hariç), tarayıcıda gerçek zamanlı.
- **Otomatik doğrulama:** her çalıştırmada model fotoğrafların kamerasıyla çizilip fotoğrafla karşılaştırılır.

Model eğitilmemiştir; kişiye özgü olan, her kişi için saniyeler süren optimizasyondur.

## 5. Burun araçları

| Temel araç | Görünüm | Aralık | | Ek araç | Görünüm | Aralık |
|---|---|---|---|---|---|---|
| Sırt kemeri | Profil | −4 / +2 mm | | Kök | Profil | ±3 mm |
| Uç çıkıklığı | Profil, alt | ±4 mm | | Uzunluk | Profil | ±5 mm |
| Uç kalkıklığı | Profil | ±15° | | Delikler arası köprü | Profil, alt | ±3 mm |
| Uç genişliği | Ön, alt | −3 / +1 mm | | Kanat açıklığı | Alt, ön | ±2 mm |
| Kanat tabanı genişliği | Ön, alt | −4 / +2 mm | | Eğrilik düzeltme | Ön | %0–100 |
| Sırt genişliği | Ön | ±2 mm | | Uç üstü çukurluğu | Profil, çapraz | ±2 mm |

Kaydırıcı değeri, bölgedeki en büyük köşe yer değiştirmesidir (genişliklerde iki ayna-eş köşe arası mesafe, uç
kalkıklığında dönüş açısı). Otomatik testlerde bütün araçlar ±%2 içinde; örneğin sırt kemeri −4 mm ayarında en büyük
kayma 4,00 mm. Aralık uçlarında yüzeyde yırtılma ya da katlanma oluşmaz. Araç seçilince kamera referans görünüme
döner; geri al ve sıfırla vardır.

## 6. Karşılaştırma ve dışa aktarma

- 6 sabit görünüm (ön, ±45°, ±90°, alt); öncesi ve sonrası aynı kamerayla, yan yana ya da perdeyle.
- Ölçüm çizgileri (alın–burun ve burun–dudak açısı, uç çıkıklığı, burun uzunluğu, genişlikler), mm fark haritası.
- 6 görünümlü PNG/PDF pafta ve tek dosyalık teslim paketi (dokulu GLB, düzenlenmiş GLB, `changes.json`, pafta).

## 7. Sonuçlar

| Kişi (geliştirme seti) | Profil burun konturu farkı | Süre (yüklemeden modele) |
|---|---|---|
| Kişi 1 | 0,75 mm | 46 s |
| Kişi 2 | 0,81 mm | 43 s |
| Kişi 3 | 0,63 mm | 46 s |

Süreler Apple M4 üzerinde, fotoğraf ve video ile ölçülmüştür. En uzun adım doku çıkarmadır (~19 s, toplamın yaklaşık
yarısı); kafa oturtma ~12 s, video ~7 s sürer.

## 8. Denenen ve bırakılan yollar

| Denenen | Sonuç |
|---|---|
| Odak uzaklığını yüz noktalarından kestirmek | Yanlış değere kaçtı; EXIF ya da 26 mm varsayımı kullanıldı |
| Burun kökünü ince ayara katmak | Profil konturu 1,45 → 4,38 mm bozuldu; bırakıldı |
| Dokuda her bölge için tek görüntü | Görüntüler arası kayma benzerliği düşürdü; çok bantlı harmanlamaya dönüldü |
| Hazır UV açıcı (xatlas) ile yüz | Burun sırtından dikiş geçti; yüz için kendi açılımımız yazıldı |
| VGGT nokta bulutu | Gerçek fotoğraflarda güvenilir değildi; akış onsuz çalışıyor |

## 9. Donanım

Ana makine Apple M4 (MPS, 16 GB birleşik bellek); yedek makine Ryzen 9 8940HX, RTX 5070 Laptop 8 GB, 16 GB RAM.
Sistem yerel çalışır, internet ve bulut gerekmez. Kurulum adımları README'dedir.

## 10. Kullanılan modeller ve lisanslar

| Bileşen | Görev | Lisans | Ticari kullanım |
|---|---|---|---|
| MediaPipe Face Landmarker, Selfie Multiclass | Yüz noktaları, silüet | Apache 2.0 | Evet |
| FLAME 2023 Open | Kafa şablonu | CC-BY-4.0 | Evet (atıf) |
| FLAME maskeleri, nokta eşlemesi | Burun bölgesi | FLAME site lisansı | Ayrıca kontrol edilmeli |
| FaceXlib BiSeNet | Yüz bölütleme | MIT (kod) | Ağırlık kaynağına bağlı |
| LaMa | Fotoğraf doldurma | Apache 2.0 | Evet |
| VGGT-1B (isteğe bağlı, kurulu değil) | Nokta bulutu | Ticari değil | Hayır |
| three.js, xatlas, PyTorch, OpenCV, FastAPI | Altyapı | MIT / BSD / Apache | Evet |

FLAME'in doku uzayı (ticari değil) kullanılmaz. Ücretli ya da kapalı 3D servisi yoktur.

## 11. Kişisel veriler

Sunucu yalnız `127.0.0.1` üzerinde çalışır; fotoğraf, video ve modeller dış sunucuya gönderilmez. Oturum klasörleri
repoya alınmaz ve etkinlik sonunda silinir.

## 12. Sınırlar

- Mutlak ölçek göz bebekleri arası ~63 mm varsayımıyla kalibre edilir; gerçek değer farklıysa mm değerleri orantılı
  sapar.
- Sistem bir simülasyondur; tıbbi tanı ya da cerrahi sonuç garantisi vermez.

## 13. İleride eklenebilecekler

Aşağıdakiler projede henüz yoktur:

1. **Yapay zekâ entegrasyonu:** yüzü analiz eden bir asistan.
2. **En uygun burun önerisi:** kişinin yüz oranlarına en uygun burnu bulup modele otomatik uygulamak.
3. **Gerçek ölçek kalibrasyonu:** kart ya da cetvel ile.
