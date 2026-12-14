---
language:
- tr
library_name: peft
base_model: Qwen/Qwen3.5-4B
base_model_relation: adapter
pipeline_tag: text-generation
tags:
- text-to-sql
- sqlite
- turkish
- lora
- qlora
- grpo
datasets:
- metunlp/birdturk
---

<p align="center"><img src="assets/sorgubaz-logo.png" alt="Sorgubaz SQL 4B proje amblemi" width="156"></p>

# Sorgubaz SQL 4B

Sorgubaz SQL 4B, Türkçe doğal dil sorusunu ve veritabanı şemasını kullanarak SQLite sorgusu üretir. Örneğin kullanıcı “Her şehirde kaç sipariş var?” diye sorduğunda model, şemadaki tablo ve sütun adlarını kullanarak çalıştırılabilecek bir sorgu yazar. Çıktı, `<sql> ... </sql>` etiketleri arasında tek bir sorgudur.

Modeli, SQL yazmayı bilmeyen kullanıcıların veritabanına Türkçe soru sorabilmesi ve kurumların soru ile şema bilgilerini kendi ortamında tutabilmesi için geliştirdik. Çıkarım, uygun donanım ve yerelde hazır model dosyalarıyla harici bir LLM API’sine ihtiyaç duymadan yapılabilir. Bu depodaki ağırlık dosyası **nihai Karma SFT LoRA adaptörüdür** ve sabitlenmiş Qwen3.5-4B temel modeliyle birlikte kullanılır.

## Yayımlanan adaptörün geliştirme sonuçları

| Veri kümesi | Sonuç eşleşmesi | Çalıştırılabilir SQL |
| --- | ---: | ---: |
| TURSpider dev · Strict EX | **%61,61 (637/1.034)** | %95,16 (984/1.034) |
| TURSpider dev · Order-aware EX | %62,67 (648/1.034) | %95,16 (984/1.034) |
| BIRDTurk dev · EX, ek veritabanı bağlamıyla | **%36,60 (560/1.530)** | %85,62 (1.310/1.530) |

**Strict EX**, aday sorguyla referans sorgunun döndürdüğü satır listelerini sıra ve tekrar sayıları dâhil karşılaştırır. **Order-aware EX**, referans sorgu `ORDER BY` içerdiğinde sırayı denetler. Diğer durumlarda satırların ve tekrar sayılarının eşleşmesi yeterlidir. **Çalıştırılabilir SQL**, belirlenen süre ve satır sınırları içinde hatasız çalışan sorguların oranıdır. Yanlış sonuç döndüren bir sorgu da bu orana dâhil olabilir. **BIRDTurk EX** için satır kümelerinin eşitliği kullanılır.

BIRDTurk’te standart girdi Türkçe soru, şema ve veri kümesinin kanıt alanını içerir. Nihai koşuda bunlara yabancı anahtarlar ve örnek değerler eklendi. Aynı GRPO 631 ağırlıklarında ek bağlamla EX %26,86’dan %31,57’ye çıktı. Nihai modelin %36,60’lık sonucu, eğitim ve girdi bağlamının birlikte değiştiği koşuya aittir. BIRDTurk’teki 1.534 geliştirme sorusundan, referans sorgusu yürütme sınırlarını aşan dört soru kapsam dışında kaldı.

## Sunumdaki benchmark karşılaştırmaları

Bu iki slayt **TURSpider dev** üzerindeki 1.034 soruyu ve 20 veritabanını kullanır. Slaytlardaki Sorgubaz sütunu **GRPO 2.151 checkpoint’inin %62,48 Strict EX** sonucunu gösterir. Depoda yayımlanan nihai Karma SFT adaptörünün ayrı sonucu **%61,61**’dir. Her iki grafikte açık sütun çalıştırılabilir SQL’i, koyu sütun Strict EX’i gösterir.

### Genel amaçlı büyük dil modelleri

![TURSpider dev üzerinde genel amaçlı modellerin sunum grafiği ve zorluk tablosu](assets/turspider-genel-modeller.png)

| Model | Strict EX | Doğru / toplam | Çalıştırılabilir SQL | Koşu |
| --- | ---: | ---: | ---: | --- |
| Claude Sonnet 5 | %67,21 | 695/1.034 | %99,52 | Kaggle Model Proxy |
| Gemini 3.6 Flash | %63,25 | 654/1.034 | %80,17 | Kaggle Model Proxy |
| **Sorgubaz SQL 4B · GRPO 2.151** | **%62,48** | **646/1.034** | **%96,71** | Yerel model ağırlıkları · Kaggle GPU |
| gpt-oss-120b | %61,70 | 638/1.034 | %98,65 | Kaggle Model Proxy |
| GPT-4 | %57,45 | 594/1.034 | %90,04 | Arşiv SQL yeniden puanlaması |
| GPT-3.5 Turbo | %56,19 | 581/1.034 | %95,65 | Arşiv SQL yeniden puanlaması |

### Text-to-SQL modelleri ve Bilge pilotu

![TURSpider dev üzerinde Text-to-SQL modellerinin sunum grafiği ve zorluk tablosu](assets/turspider-uzman-modeller.png)

| Model | Strict EX | Doğru / toplam | Çalıştırılabilir SQL | Koşu |
| --- | ---: | ---: | ---: | --- |
| **Sorgubaz SQL 4B · GRPO 2.151** | **%62,48** | **646/1.034** | **%96,71** | Yerel model ağırlıkları · Kaggle GPU |
| XiYanSQL-QwenCoder-7B-2504 | %58,61 | 606/1.034 | %89,94 | NF4 · Kaggle GPU |
| Hati Glint SQL 9B v1 | %58,03 | 600/1.034 | %92,84 | NF4 · Kaggle GPU |
| TurkcellSQL | %47,68 | 493/1.034 | %69,15 | Arşiv SQL yeniden puanlaması |
| SambaLingoSQL | %23,21 | 240/1.034 | %53,48 | Arşiv SQL yeniden puanlaması |
| TrendyolSQL | %20,89 | 216/1.034 | %29,59 | Arşiv SQL yeniden puanlaması |
| Bilge-9B-base · Pilot | %16,00 | 24/150 | %60,67 | llama.cpp · Kaggle CPU |

### Zorluğa göre Strict EX

Easy, Medium, Hard ve Extra etiketleri TURSpider’ın özgün zorluk sınıflarıdır. Bilge’nin oranları pilot alt kümesinden gelir. Gemini 3.5 Flash-Lite bu zorluk tablosunda yer alır.

| Model | Easy | Medium | Hard | Extra |
| --- | ---: | ---: | ---: | ---: |
| **Sorgubaz SQL 4B · GRPO 2.151** | **%82,26** | **%65,70** | **%50,57** | **%36,75** |
| Claude Sonnet 5 | %83,47 | %67,49 | %64,94 | %44,58 |
| Gemini 3.5 Flash-Lite | %82,66 | %66,82 | %57,47 | %50,60 |
| gpt-oss-120b | %79,44 | %59,42 | %59,77 | %43,37 |
| XiYanSQL-QwenCoder-7B-2504 | %77,42 | %61,21 | %48,28 | %34,34 |
| Hati Glint SQL 9B v1 | %77,02 | %60,99 | %48,28 | %31,93 |
| Bilge-9B-base · Pilot | %36,11 (13/36) | %9,23 (6/65) | %16,00 (4/25) | %4,17 (1/24) |

**Karşılaştırmanın kapsamı.** TURSpider’da üretim bütçesi Sorgubaz için 512, dış API modelleri, XiYanSQL ve Hati için 1.024 yeni tokendı. Arşiv satırları, TURSpider yazarlarının paylaştığı SQL çıktılarının proje puanlayıcısıyla yeniden puanlanmasıdır. Özgün üretim ayarları arşiv çıktılarında korunur. Bilge pilotu 150 soruyu kapsar. Sonuçlar geliştirme kümesinde gözlenen koşulara aittir. [Proje sonuç özetleri](results/comparisons/turspider) · [TURSpider yayın sonuçları ve arşivi](https://github.com/alibugra/TURSpider#results)

## Mimari ve eğitim

Qwen3.5-4B’nin dil bileşeni, üç Gated DeltaNet ve bir Full Attention bloğundan oluşan diziyi sekiz kez tekrarlar. 32 bloğun her birinde bir MLP bulunur. Eğitimde 4-bit NF4 ve double quantization ile saklanan temel ağırlıklar sabit tutuldu. LoRA, sekiz Full Attention bloğundaki `q_proj`, `k_proj`, `v_proj` ve `o_proj` ile 32 bloğun MLP bölümündeki `gate_proj`, `up_proj` ve `down_proj` modüllerine uygulandı. Rank 16, alpha 32 ve dropout 0,05 ile **128 projeksiyonda 21.233.664 eğitilebilir parametre** kullanıldı.

| Eğitim aşaması | Kullanılan veri ve yöntem | Kayda geçen süre |
| --- | --- | ---: |
| Temel SFT | 8.604 filtrelenmiş TURSpider eğitim örneği, 2.151 optimizer adımı | 03:07:07 |
| GRPO | Her eğitim sorusuna dört SQL adayı, SQLite sonucuna dayalı ödül, 2.151 optimizer adımı | 35:22:25 |
| Nihai Karma SFT | GRPO 2.151’den başlayarak 1.600 TURSpider + 1.600 BIRDTurk örneği, 800 optimizer adımı | 01:46:05 |

Üç aşama Kaggle Notebook ortamında **2 × NVIDIA Tesla T4** ile yürütüldü. İki SFT koşusunun ve dört GRPO segmentinin toplam kayıtlı eğitim süresi **40 saat 15 dakika 37 saniye**. GRPO sırasında model 34.416 SQL adayı üretti. Ödül, adayın SQLite’ta çalışmasını ve referans sorguyla aynı sonucu vermesini dikkate aldı. [Eğitim loglarından çıkarılan adım kayıtları](results/run-logs/README.md) ve [eğitim yöntemi](docs/methodology.md) depoda yer alır.

## Yerel kullanım

Model ilk kurulumda Qwen3.5-4B'nin sabitlenmiş ağırlıklarını ve tokenizer dosyalarını Hugging Face'ten alır. Bu dosyalar ve yazılım bağımlılıkları hazır olduğunda `HF_HUB_OFFLINE=1` ile sorgu üretimi çevrimdışı çalışabilir. Aşağıdaki yükleyici NF4 quantization için uyumlu bir NVIDIA GPU ve CUDA ortamı kullanır. Kayıtlı Kaggle bağımlılıkları [requirements-kaggle.txt](requirements-kaggle.txt) dosyasındadır.

Model deposunu indirdikten sonra repo kökünden çalıştırın:

```python
from src.model import load_final_model
from src.data import SYSTEM_PROMPT

model, tokenizer = load_final_model()
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {
        "role": "user",
        "content": (
            "Schema:\nCREATE TABLE siparisler (id INTEGER, sehir TEXT);"
            "\n\nQuestion: Her şehirde kaç sipariş var?"
        ),
    },
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Model SQL metni üretir. Uygulamanın sorguyu çalıştırmadan önce denetlemesi ve veritabanı erişim yetkilerini yönetmesi gerekir.

## Eğitim ve kaynaklar

- Temel model, [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) revizyonu üzerine 4-bit NF4 ve LoRA ile uyarlanmıştır.
- Temel SFT'de 8.604 [TURSpider](https://github.com/alibugra/TURSpider) örneği kullanıldı. GRPO, SQLite'ta yürütmeye dayalı ödülle eğitildi. Nihai Karma SFT, 2.151. GRPO adımından başlayarak TURSpider ve [BIRDTurk](https://huggingface.co/datasets/metunlp/birdturk) kaynaklarından 1.600'er örnek kullandı.
- [Model kaydı ve adaptör SHA-256 değeri](models/final-model.json), [doğrulanmış sonuçlar](results/final/verified_results.json) ve [değerlendirme yöntemi](docs/methodology.md) depoda yer alır. Veri kümeleri için özgün dağıtımları kullanın. Projenin düzeltilmiş TURSpider split'leri ayrı deney arşivine aittir.

## Lisans ve atıf

**Sorgubaz SQL 4B uyarlamasının geliştiricisi:** Metehan Kızılcık. [Proje lisans bildirimi](NOTICE)

Qwen3.5-4B temel modeli Apache 2.0 kapsamında yayımlanmıştır. [Qwen3.5-4B lisans metni](licenses/Qwen3.5-4B-Apache-2.0.txt)
