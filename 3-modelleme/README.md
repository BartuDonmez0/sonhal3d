# Pro Sicht — Fotoğraftan 3D Burun Simülasyonu

**Marmara Bölgesi Yapay Zekâ Hackathonu (5–6 Aralık 2026)** kapsamında geliştirilmiş; telefonla çekilmiş en az 3 fotoğraftan (ve isteğe bağlı ±90° profil fotoğrafları + 5–10 sn kısa videodan) **kişinin kendisine benzeyen, gerçek ten dokulu 3D kafa modeli** üreten, **12 anatomik burun düzenleme aracıyla (`mm` / `derece` / `%`)** gerçek zamanlı simülasyon yapan ve **6 standart klinik görünümde öncesi/sonrası karşılaştırma + pafta çıktısı** sunan uçtan uca uygulamadır.

---

## 1. Öne Çıkan Özellikler (Zorunlu + Tüm Ek Puan Özellikleri)

- **Akıllı Girdi & Kalite Kontrolü (`F1`, `F2`, `F13`):**
  - Ön (`0°`), Sağ Çapraz (`~45°`) ve Sol Çapraz (`~45°`) zorunlu fotoğraflar + Sağ/Sol Profil (`±90°`) ve **Kısa Video (`5–10 sn`, +5 bonus puan)** desteği.
  - Yüz varlığı, bulanıklık (Laplacian varyansı), poz açısı (`Yaw/Pitch/Roll`), kadraj oranı, aydınlatma dengesi, nötr ifade (blendshape analizi) ve gözlük/alın kontrolü ile anlaşılır Türkçe uyarılar.
  - Kısa videodan farklı dönüş açılarındaki en net ve nötr karelerin otomatik seçimi.
- **Kişiye Özgü 3D Kafa & Burun Rekonstrüksiyonu (`F3`, `< 5 saniye` — +20 Hız Bonusu):**
  - Sabit topolojili FLAME kafa şablonu Phong eğrisel alt-bölümleme ile **39.904 pürüzsüz üçgene** yükseltilir ve bazal görünüm için anatomik burun delikleri oluşturulur.
  - İki aşamalı **PyTorch (`CUDA` / `MPS` / `CPU`)** çok açılı optimizasyon: önce rijit kamera pozları kilitlenir, ardından 468 3D yüz noktası ve **profil fotoğraflarından çıkarılan alt-piksel gerçek burun sırtı silüeti** kullanılarak kişinin gerçek kemeri, uç çıkıklığı, kanat genişliği ve aks eğriliği milimetrik olarak modele aktarılır.
- **Dikiş İzsiz Çok Açılı Ten Dokusu (`F4`):**
  - Z-buffer görünürlük testi (burun kanadının karşı yanağa izdüşmesini engeller), `CIE Lab` renk/ışık eşitleme ve **2 seviyeli Çok Bantlı (Laplacian) Harmanlama** ile göz, kaş, dudak ve ten dokusu net ve izsiz giydirilir; fotoğraflarda görünmeyen arka kafa/boyun bölgeleri kişinin kendi ten renginden çok ölçekli difüzyonla tamamlanır.
- **12 Burun Düzenleme Aracı (`F6`, `F7`, `F11`, `F14`):**
  - **6 Temel Araç:** Burun Sırtı Kemeri (`mm`), Burun Ucu Çıkıklığı (`mm`), Burun Ucu Kalkıklığı (`derece`), Burun Ucu Genişliği (`mm`), Kanat Tabanı Genişliği (`mm`), Burun Sırtı Genişliği (`mm`).
  - **6 Ek Araç:** Burun Kökü (`mm`), Burun Uzunluğu (`mm`), Delikler Arası Köprü (`mm`), Kanat Açıklığı (`mm`), Eğrilik Düzeltme (`%`), Uç Üstü Çukurluğu (`mm`).
  - Araç seçildiğinde kamera otomatik olarak referans klinik açıya döner (`F7`); Geri Al (`Undo`), İleri Al (`Redo`) ve Sıfırla (`Reset`) desteklenir (`F11`).
- **Karşılaştırma, Klinik Ölçümler, Fark Haritası ve Pafta (`F8`–`F10`, `F15`–`F19`):**
  - Tek tıkla **6 Standart Klinik Açı** (`Ön 0°`, `±45°`, `±90°`, `Alt`).
  - Senkronize **Yan Yana**, sürüklenebilir **Kaydırmalı Perde (Wipe)** ve **Tekli** görünümler.
  - Canlı **Anatomik Ölçüm Çizgileri** (Alın–Burun açısı, Burun–Dudak açısı, Uç çıkıklığı, Burun uzunluğu, Orta çizgi sapması, Kanat/Sırt genişlikleri).
  - `mm` cinsinden renkli **3D Fark Haritası (Heatmap)**.
  - Tek tıkla 6 görünümün öncesi/sonrasını içeren **PNG ve A4 PDF Klinik Pafta** üretimi.
  - Düzenlenmemiş (`Öncesi`) ve düzenlenmiş (`Sonrası`) dokulu **GLB**, **OBJ + MTL + PNG** ve **Değişiklikler JSON** dışa aktarma.

---

## 2. Kurulum ve Çalıştırma Adımları

### Gereksinimler
- **Python:** 3.10 – 3.12 (`uv` kuruluysa otomatik yönetilir)
- **Node.js:** 18+ (`npm` ile ön uç derlemesi için)
- **Donanım:** NVIDIA CUDA GPU (önerilen, ~1.5–3 sn üretim), Apple Silicon M1/M2/M3 MPS (~3–5 sn üretim) veya standart CPU (~6–12 sn üretim). Sistem aktif hızlandırıcıyı otomatik seçer.

### Hızlı Başlatma (macOS / Linux)
```bash
chmod +x start.sh
./start.sh
```
Ardından tarayıcıda **`http://127.0.0.1:8000`** adresini açın.

### Hızlı Başlatma (Windows — NVIDIA GPU Bilgisayar)
```bat
start_windows.bat
```
Ardından tarayıcıda **`http://127.0.0.1:8000`** adresini açın.

### Geliştirme Modunda Ayrı Çalıştırma (İsteğe Bağlı)
```bash
# Terminal 1 — Arka Uç (FastAPI)
cd backend
uv sync
uv run python download_assets.py
uv run uvicorn app.main:app --reload --port 8000

# Terminal 2 — Ön Uç (Vite + React + Three.js)
cd frontend
npm install
npm run dev
```

---

## 3. Mimari Özeti ve Ölçek Kalibrasyonu

```text
[Fotoğraflar (Ön, ±45°, ±90°) + Kısa Video]
        │
        ▼
1. MediaPipe Face Landmarker + OpenCV (analyzer.py)
   ├─ Poz (Yaw/Pitch/Roll), bulanıklık, ışık ve nötr ifade kontrolü
   ├─ Kısa videodan açı dilimlerine göre en keskin karelerin seçimi
   └─ Profil fotoğraflarda Lab renk geçişiyle alt-piksel burun sırtı silüeti çıkarma
        │
        ▼
2. Çok Açılı 3D Kafa & Burun Optimizasyonu (flame_template.py + reconstructor.py)
   ├─ FLAME 2023 Open uyumlu sabit topoloji -> Phong alt-bölümleme (39.904 üçgen)
   ├─ Aşama 1: Rijit kafa/kamera pozlarının (PnP + PyTorch Adam) kilitlenmesi
   ├─ Aşama 2: Çok açılı 3D nokta + profil kemer silüeti optimizasyonu ve 2 katmanlı RBF deformasyon
   └─ Antropometrik ölçek: 1.0 GLTF/OBJ birimi = 1.0 metre (0.001 birim = tam 1.0 mm)
        │
        ▼
3. Çok Açılı UV Doku Harmanlama & Dışa Aktarma (reconstructor.py + exporter.py)
   ├─ Z-buffer görünürlük testi + CIE Lab renk eşitleme + Çok bantlı UV harmanlama (1024×1024)
   └─ Dokulu GLB, OBJ+MTL+PNG, seyrek 12 burun morph paketi ve değişiklik JSON üretimi
        │
        ▼
4. Gerçek Zamanlı 3D Cerrahi Arayüz (React + TypeScript + Three.js)
   └─ 60 FPS 12 burun aracı, yan yana & perde karşılaştırma, mm fark haritası, açı ölçümleri, PNG/PDF pafta
```

---

## 4. Kullanılan Modeller, Kütüphaneler ve Lisans Beyanı

Yarışma kuralları (Bölüm 10.3) uyarınca kullanılan tüm açık kaynak model, varlık ve kütüphanelerin lisansları aşağıda eksiksiz belirtilmiştir:

| Bileşen / Model | Kullanım Amacı | Lisans | Ticari Kullanım Durumu |
| :--- | :--- | :--- | :--- |
| **MediaPipe Face Landmarker** (`face_landmarker.task` & `canonical_face_model.obj`) | 478 3D yüz noktası, kafa pozu ve ifade analizi | **Apache-2.0** | Ticari kullanıma **açık** |
| **FLAME 2023 Open Topolojisi** | Sabit topolojili 3D kafa ağı mimarisi | **CC-BY-4.0** | Model topolojisi ticari kullanıma **açık** *(hazır PCA doku verisi kullanılmamıştır; doku tamamen kişinin kendi fotoğraflarından üretilir)* |
| **Yardımcı Şablon UV / Landmark Eşleme Dosyaları** (`head_template.obj`, `uv_face_mask.png`, `mediapipe_landmark_embedding.npz` — DECA / STEER akademik repolarından) | 5023-vertex standart FLAME UV koordinat düzeni ve MediaPipe üçgen eşlemesi | **MPI FLAME / Akademik Araştırma Lisansı** | **⚠️ Dikkat (Bölüm 10.3 İşareti):** Bu yardımcı eşleme dosyalarının kaynak repoları akademik/ticari olmayan araştırma lisansı taşır. Ticari ürüne geçişte doğrudan resmi `FLAME 2023 Open (CC-BY-4.0)` paketiyle birebir değiştirilebilir. |
| **PyTorch, NumPy, SciPy, OpenCV, Trimesh, pygltflib, FastAPI** | Arka uç optimizasyon, görüntü işleme ve GLB üretimi | **BSD-3 / Apache-2.0 / MIT** | Ticari kullanıma **açık** |
| **React, Three.js, Vite, Tailwind CSS, jsPDF, Lucide** | 3D web arayüzü, karşılaştırma ve PDF pafta üretimi | **MIT** | Ticari kullanıma **açık** |

*Kapalı veya ücretli hiçbir üçüncü parti 3D üretim / rekonstrüksiyon API'si kullanılmamıştır.*

---

## 5. Kişisel Verilerin Korunması (KVKK)

- Tüm fotoğraf, video ve üretilen 3D kafa modelleri **%100 lokal cihaz belleğinde (RAM)** işlenir; hiçbir dış sunucuya veya bulut API'sine gönderilmez.
- Arayüzdeki **"Kişisel Verileri Sil (KVKK)"** düğmesi (`DELETE /api/sessions`) veya sunucunun kapatılması ile bellekteki tüm yüz verileri ve 3D modeller anında kalıcı olarak temizlenir.
- `.gitignore` yapılandırması gönüllü fotoğraf, video ve `.glb` çıktılarının yanlışlıkla depoya eklenmesini engeller.
