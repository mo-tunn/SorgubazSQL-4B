# Eğitim ve değerlendirme

1. **Temel SFT.** Qwen3.5-4B NF4 taban modeli, 8.604 TURSpider train satırında iki T4 ile bir epoch eğitildi. Strict dev skoru 472/1.034’ten 619/1.034’e çıktı.
2. **Hedefli SFT.** Gold ve Claude Sonnet 5 kolları sırasıyla 611 ve 597 doğru aldı. Tam GRPO, 619 doğru alan temel SFT ile başladı.
3. **GRPO.** 8.604 prompt, prompt başına dört aday, 34.416 üretim ve 2.151 optimizer adımı. Ödül tam yürütme eşleşmesini, kısmi satır örtüşmesini ve geçerli veya etiketli SQL’i puanladı. 631, 1.115, 1.764 ve 2.151. adımlar sırasıyla 635, 611, 646 ve 646 doğru aldı.
4. **BIRDTurk aktarımı.** 631. adımda grounding skoru %26,86’dan %31,57’ye çıkardı. BIRDTurk’e özel SFT, BIRDTurk’te %39,41 ve TURSpider’da %53,19 aldı. 631’den başlayan 50/50 karışım, TURSpider’da %59,96 ve BIRDTurk’te %36,34 aldı.
5. **Nihai Mixed SFT.** Aynı 1.600 TURSpider ve 1.600 BIRDTurk satırı, bir epoch, 800 güncelleme ve 8e-6 öğrenme oranıyla 2.151. adım GRPO adaptörüne uygulandı. Sonuçlar **%61,61** ve **%36,60**.

Saf GRPO Segment 4, TURSpider’da %62,48 aldı. BIRDTurk uzman adaptörü, BIRDTurk’te %39,41 aldı. Nihai model seçimi iki veri seti için tek adaptör kullanma hedefine göre yapıldı.

## Strict dev protokolleri

- **TURSpider.** 1.034 düzeltilmiş gold sorgusu. Sonuçların sırası ve tekrarları dahil tam eşitlik. Greedy üretim ve 512 yeni token. Kaynak commit `49bb962d60bac1718e33113fb8ca4a7824e53bb2`. [TURSpider kaynağı](https://github.com/alibugra/TURSpider)
- **BIRDTurk.** 1.534 dev sorusunun 1.530’u puanlandı. Dört gold sorgusu, süre veya sonuç boyutu sınırını aştığı için kapsam dışı kaldı. Tam sonuç kümesi eşitliği, 1.024 yeni token ve greedy üretim kullanıldı. Nihai prompt, Türkçe soruya evidence, yabancı anahtarlar ve örnek metin değerleri ekler. Sabit veri revizyonu `bb1c95577395223a8f893693b164bd8384089c7a`. [BIRDTurk kaynağı ve lisansı](https://huggingface.co/datasets/metunlp/birdturk)

Her iki skorlayıcı SQLite’ı salt okunur çalıştırır ve DQS_DML ayarını kapatır. Raporlanan skorlar dev sonuçlarıdır.

## Eğitim kayıtları

Bu dağıtım nihai adaptörü, eğitim ve değerlendirme özetlerini ve değerlendirme kodunu içerir. Tarihsel Kaggle koşularının yeniden çalıştırılması için ilgili veri paketleri, hazırlanmış split’ler ve önceki checkpoint’ler de gerekir.

Herkese açık eğitim kayıtları, indirilen koşu arşivlerinden alınan sayısal ölçümleri içerir. [Adım kayıtları, segment süreleri ve holdout ölçümleri](../results/run-logs/README.md)
