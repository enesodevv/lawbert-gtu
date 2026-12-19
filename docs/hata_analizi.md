# Hata analizi (ilk hâl): BERTurk tail-512, seed 42

Kaynak: `preds/berturk_tail_s42.jsonl`. Test setinde 199 hata var; bunlardan 30’u rastgele seçildi (`random.seed(42)`, `python -m lawbert.errors`). Her örneğin son `[MASK]`’ten önceki 45 kelimesi okunup kategoriye ayrıldı. Ayrıntılar: `results/errors_berturk_tail_s42.csv`.

> Kategoriler tek bir okumayla verildi. Rapora girmeden önce ikinci bir kişinin CSV’deki `kategori` sütununu kontrol etmesi iyi olur.

| Kod | Kategori | Sayı (30) | Örnek doc_id | Açıklama |
|---|---|---:|---|---|
| K4 | Belirleyici kelime kalıp cümlenin içinde maskeli | 7 | `JUD-f6b17436bf85` | “Temyiz isteminin [MASK] gerektiği düşünülmektedir” (Danıştay) ya da “esastan [MASK] ilişkin” (istinaf). Cümle kalıbı ONAMA, RED ve BOZMA için aynı, ayırt eden kelime silinmiş. |
| K1 | Metin sadece künyeden ibaret | 6 | `JUD-576fcbb91aca` | Yaklaşık 70 token: daire, esas no, mahkeme ve tek `[MASK]`. Gerekçe ve hüküm tamamen silinmiş; model çoğunluk sınıfına (ONAMA) kayıyor. |
| K2 | DÜZELTME tanınmıyor | 6 | `JUD-956024b35017` | Gerçek sınıf DÜZELTME, tahmin ONAMA ya da BOZMA (bu örnekte ONAMA, olasılık 0,99). Eğitimde yalnızca 339 örnek var. |
| K3 | Son pencerede hüküm kalıbı yok | 6 | `JUD-d195ec01de7d` | Hüküm paragrafının tamamı tek `[MASK]` olmuş; okunan son kısım kanun alıntısı ya da uzun gerekçe. Çoğu uzun karar (örnekte yaklaşık 3.300 token). |
| K5 | Genel Kurul / usul geçmişi anlatımı | 3 | `JUD-1dc15a7e9abd` | Metnin sonu önceki kararların özeti (direnme, uyma, görevli daire). GÖNDERME ve RED, BOZMA ile karışıyor. |
| K6 | Diğer: ipucu var, model yanlış | 2 | `JUD-0d7cd870c6f0` | Gerekçe bozmayı açıkça gösteriyor (“karar düzeltme itirazlarının kabulüyle…”) ama tahmin ONAMA. |

## Tüm test setinde destekleyici sayılar

- **K1 (sadece künye):** 2.262 test kararının **186’sı (%8,2)** 60 kelimeden kısa ve tek `[MASK]` içeriyor. tail-512’nin doğruluğu bu kararlarda %83,9, diğerlerinde %91,9. 199 hatanın 30’u bu gruptan. Maskesiz eski sürümde (Zenodo v1) aynı kararlar tam metinli.
- **En sık karışma (karışıklık matrisi):** gerçek BOZMA → tahmin ONAMA, 54 karar (head’de 91). İkincisi ONAMA → BOZMA, 27 (head’de 80).
- **DÜZELTME:** 43 kararın yalnızca 13’ü doğru (head’de 6). F1 tail’de 44,1, head’de 22,6.
