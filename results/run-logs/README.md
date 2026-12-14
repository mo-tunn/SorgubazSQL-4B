# Eğitim kayıtları

Bu CSV dosyaları, Kaggle’dan indirilen eğitim arşivlerindeki `trainer_state.json` ve `training_summary.json` kayıtlarından hazırlanmıştır. Yalnızca model eğitimi ve değerlendirmeyle ilgili sayısal alanlar yayımlanmıştır.

| Dosya | İçerik |
| --- | --- |
| [Temel SFT](base-sft.csv) | 2.151 optimizer adımında loss, öğrenme oranı ve gradient normu |
| [GRPO](grpo.csv) | Dört segmentte toplam 2.151 optimizer adımında loss, reward, KL, completion length ve adım süresi |
| [Karma SFT](mixed-sft.csv) | 800 optimizer adımında loss, öğrenme oranı ve gradient normu |
| [Karma SFT holdout](mixed-sft-holdout.csv) | TURSpider ve BIRDTurk için 0. ve 800. adımlardaki ayrı holdout loss ölçümleri |
| [Koşu süreleri](runtime.csv) | İki SFT koşusu ve dört GRPO segmentinin saniye cinsinden eğitim süreleri |

GRPO checkpoint’leri önceki segmentlerin adım geçmişini de içerir. Her adımı yalnızca gerçekleştiği segmentte gösterdik. GRPO’daki loss ve adım başına ortalama reward, eğitim sinyalleridir. Geliştirme kümesindeki görev başarısı için [benchmark sonuçlarına](../final/verified_results.json) bakılabilir.
