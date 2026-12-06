# Estetik3D Sunum — Konuşmacı notları

## 1. Estetik3D

Merhaba, biz Mehmet Salih Tüysüz, Kadir Duyan ve Bartu Dönmez. Estetik3D, burun estetiği düşünen kişinin sonucu ameliyattan önce, kendi yüzünde ve 3D olarak görmesini sağlıyor. Girdi telefonla çekilmiş birkaç fotoğraf, isteğe bağlı kısa video. Çıktı kişinin kendi ten dokusu giydirilmiş, döndürülebilir 3D kafa; 12 burun aracı ve öncesi/sonrası karşılaştırması.

## 2. Hasta sonucu ancak ameliyattan sonra görüyor

Bugün hasta, cerrahın tarifini ya da tek açılı bir fotoğraf düzenlemesini görüyor. Biz kişinin kendi yüzünden 3D model kuruyoruz. Üç adım: fotoğraf yükle, dokulu 3D kafa çıksın, burnu düzenle ve karşılaştır.

## 3. Fotoğraftan dokulu GLB'ye beş adım

Akış tamamen yerel çalışıyor. Önce fotoğraf kalitesini kontrol ediyoruz. Sonra açık lisanslı FLAME kafa şablonunu bütün açılardaki yüz noktalarına aynı anda oturtuyoruz. Ardından yalnız burun bölgesini kişinin kendi burun noktalarına ve profil silüetine göre ince ayarlıyoruz. Son olarak fotoğraflardan dokuyu modele aktarıp GLB olarak tarayıcıya veriyoruz. VGGT nokta bulutu bir güçlendirici; kalite kontrolünü geçemezse akış onsuz devam ediyor.

## 4. Kişinin kendi burnu, kendi teni

Yarışma ortalama burnu kabul etmiyor; bizim burnumuz kişiye özgü. Burun bölgesindeki köşeler serbestçe kayıyor, kişinin burun noktalarına ve profil silüetine oturuyor. Doku tamamen fotoğraftan geliyor; kendi UV açılımımızı yaptık, görünürlük testi ve açıya göre ağırlıkla dikişsiz harmanlıyoruz. Ayrıca düzenlemeyi kişinin kendi fotoğrafı üzerinde gösteren bir modumuz var.

## 5. 12 araç, gerçek milimetre

Altı temel ve altı ek aracın hepsi çalışıyor. Kaydırıcıdaki değer modelde birebir o kadar milimetre ya da derece değişiklik yapıyor; örneğin sırt kemerini eksi 4 yaptığımızda dışa aktarılan modelde en büyük köşe kayması tam 4,00 mm. Karşılaştırma tarafında 6 sabit görünüm, yan yana ve perde, ölçüm çizgileri, milimetre fark haritası ve pafta var. Teslim için tek tıkla ZIP paketi üretiyoruz.

## 6. Açık modeller, yerel işlem

Kullandığımız her model açık ve README'de lisansıyla listeli. Ticari olmayanları işaretledik: VGGT-1B ağırlıkları ticari değil ve FLAME maskelerinin lisansı ticari kullanım için ayrıca kontrol edilmeli. Ücretli bir 3D servisi kullanmıyoruz. Bütün işlem yerel; fotoğraflar hiçbir dış sunucuya gitmiyor.

## 7. Neyi biliyoruz, neyi geliştireceğiz

Sınırlarımızı açıkça söylemek istiyoruz. Mutlak ölçek, göz bebekleri arası yaklaşık 63 mm varsayımına dayanıyor. VGGT gerçek verilerde kalite kapısını çoğu zaman geçemiyor; akış bu yüzden onsuz da çalışacak şekilde tasarlandı. Gözlük ve kötü ışık dokuyu bozuyor, bu yüzden yükleme ekranında ipucu gösteriyoruz. Sırada gerçek ölçek kalibrasyonu, videodan daha fazla açı ve cerrah için paylaşım akışı var. Teşekkürler.
