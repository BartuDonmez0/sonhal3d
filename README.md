# Estetik3D — Fotoğraftan 3D Burun Simülasyonu

Marmara Bölgesi Yapay Zekâ Hackathonu (5–6 Aralık 2026, Pro Sicht iş birliği) projesi.
Ekip: Mehmet Salih Tüysüz · Kadir Duyan · Bartu Dönmez — Repo: https://github.com/m-salihtysz/3D-ESTETIK

Telefonla çekilmiş birkaç fotoğraftan kişinin kendisi gibi görünen, kendi ten dokusu giydirilmiş 3D kafa üretir;
burnu 12 araçla mm / derece cinsinden düzenletir; sonucu 6 standart görünümde öncesi / sonrası (yan yana ve perde)
karşılaştırır; dokulu GLB, değişiklik JSON'u ve PNG / PDF pafta olarak dışa aktarır.

**Proje klasörü: [`burun3D/`](burun3D/)** · Kurulum, gereken donanım, mimari, kullanılan modeller ve lisanslar:
**[burun3D/README.md](burun3D/README.md)** · Sunum: [`burun3D/docs/sunum/`](burun3D/docs/sunum/)

Hızlı başlangıç (macOS):
```bash
cd burun3D
bash setup_mac.sh      # ortam + model dosyaları (FLAME elle indirilir, README §3.3)
bash run.sh            # http://127.0.0.1:8000
```

Fotoğraflar yalnız yerel bilgisayarda işlenir; kişisel veri ve model dosyaları repoda yer almaz (KVKK).
