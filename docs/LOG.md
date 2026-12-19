# LawBERT deney günlüğü

Her `train.py` koşusu otomatik olarak `results/run_log.jsonl` dosyasına bir satır ekler
(parametreler, dev skorları, test macro-F1, sınıf bazında F1, süre, GPU, kütüphane sürümleri).
Bu dosyaya elle yazılanlar: kararlar ve gözlemler.

## 2026-11-10 — Başlangıç
**Veri (TurkVerdict)**: train 18.090 / dev 2.262 (`dev_masked.jsonl`) / test 2.262. DÜŞME'nin hiç örneği yok → 5 sınıf üzerinden macro-F1.
**Bulgu**: Sonuç ifadeleri her yerde `[MASK]`; her kararın son kelimesi `[MASK]`. Maskeden önceki ifade sınıfı büyük ölçüde belli ediyor
(son [MASK] öncesi 2 kelimelik tablo: test doğruluğu %76.1, kapsama %92.1).
**Sabit ayarlar (yazarlarla aynı)**: lr 2e-5, efektif batch 16, 3 epoch, weight decay 0.01, en iyi model dev macro-F1'e göre, max 512 token.
**Seed'ler**: 42, 43, 44.
**Metrik**: macro-F1, 5 sınıf (`score.py`). İkincil: yazarlar tarzı (sadece görülen sınıflar).

### Baseline'lar (test, macro-F1) — `baselines.py`
| Yöntem | macro-F1 |
|---|---|
| Majority (ONAMA) | 10.11 |
| TF-IDF + LR, ilk 300 kelime | 75.14 |
| TF-IDF + LR, son 300 kelime | 82.92 |
(300 kelime = 512 token'a vekil; gerçek token oranı `analyze_data.py` ile doğrulanacak.)
Ali'nin kelime kuralı (31.3 / 42.8) bu veride yeniden üretilmedi, kuralı bilmiyoruz.

### Açık sorular
- Kararların kaçı gerçekten 512 token'ı aşıyor? (`analyze_data.py`, token kısmı henüz çalıştırılmadı)
- BERTurk + head-512 yayımlanan 75.3'ü tutturuyor mu?
- Casing kontrolü: 3 tokenizer (train.py başında örnek token çıktısı basılıyor).

## Koşular
(Otomatik kayıt: results/run_log.jsonl. Buraya yorum ekle.)

## 2026-12-19 — Casing kontrolü: uncased modeller (bert128k, legal)
**Soru**: `KocLab-Bilkent/BERTurk-Legal` deposunda yalnızca `vocab.txt` var (tokenizer_config yok); `config.json`'a göre tabanı `dbmdz/bert-base-turkish-128k-uncased`.
HF varsayılanı (`do_lower_case=True`, `strip_accents=None`) aksanları siler ve `I`'yı `i` yapar: `düzeltilerek → duzelt ##ilerek`, `BOZULMASINA → bozulmasina`.
Vocab'ın 57 bininde ş/ç/ğ/ö/ü/ı var, yani "düzeltmek" (Türkçe küçük harf + `strip_accents=False`) cazip görünüyor.
**Test** (`scripts/tokenizer_probe.py`): test setinden 60 karar, %15 maske, MLM top-1 doğruluğu:

| Model | HF varsayılanı | Türkçe küçük harf, aksan korunur |
|---|---:|---:|
| BERTurk-Legal | **73,3** | 54,5 |
| BERT-TR-128k | **72,6** | 50,6 |

**Karar**: Her iki model de ön eğitimde aksanı silinmiş metin görmüş; **HF varsayılanı doğru**, `train.py` değişmeden kullanılır.
Yan not: Türkçe küçük harfe çevirmek `[MASK]`'i de `[mask]` yapıp `[`, `mask`, `]` diye bölüyor; ileride biri denerse buna dikkat.
Yan not 2: Hukuk ön eğitimi bu veride MLM'i sadece 0,7 puan iyileştiriyor (73,3 vs 72,6); sınıflandırmada büyük fark beklememek gerek.

## 2026-12-19 — BERTurk-Legal, head ve tail, 3 seed
Koşular: Colab T4, koşu başına 26–29 dk, `--ckpt-dir /content/ckpt` (ağırlıklar Drive'a yazılmadı). Ayarlar diğer modellerle aynı; tokenizer HF varsayılanı (yukarıdaki casing kontrolü).
BERTurk-Legal, BERT-TR-128k-uncased'in hukuk metinleriyle sürdürülmüş ön eğitimi; **hukuk ön eğitiminin etkisi için asıl kıyas 128k**, BERTurk farklı bir vocab/casing taşıdığı için ikincil.

| Model | head-512 | tail-512 | tail − head | dev head | dev tail |
|---|---:|---:|---:|---:|---:|
| BERTurk | 74,68 ± 0,44 | 82,56 ± 0,15 | +7,88 | 75,21 | 83,34 |
| BERT-TR-128k | 75,61 ± 0,92 | 82,59 ± 0,37 | +6,98 | 76,58 | **84,75** |
| BERTurk-Legal | **76,43 ± 0,35** | **84,39 ± 0,54** | +7,96 | **77,28** | 83,51 |

Test macro-F1, 3 seed ortalaması ± standart sapma; dev sütunları 3 seed ortalaması.

**Farklar gerçek mi?** Aynı seed'ler eşlenerek 2.000 tekrarlı bootstrap (test kararları yeniden örneklenir, 3 seed'in farkı ortalanır):

| Kıyas | head | tail |
|---|---|---|
| Legal − 128k (hukuk ön eğitimi) | +0,81, %95 GA [−0,79, +2,39] | **+1,80, [+0,54, +3,14]** |
| Legal − BERTurk | +1,75, [+0,06, +3,46] | +1,83, [+0,36, +3,32] |
| 128k − BERTurk (vocab/casing) | +0,93, [−0,81, +2,76] | +0,03, [−1,39, +1,45] |

tail'de "yalnızca 128k doğru / yalnızca Legal doğru" karar sayıları: s42 26/45, s43 32/51, s44 31/38; üç seed'de de Legal lehine.
**Çekince**: Dev setinde tail'de 128k Legal'den önde (84,75 vs 83,51). Test farkı anlamlı ama dev ile çelişiyor; raporda "hukuk ön eğitimi tail'de testte ~1,8 puan, head'de belirsiz" diye yazılmalı, kesin üstünlük diye değil.

**Fark nereden geliyor?** Sınıf bazında F1 (3 seed ort.):

| | ONAMA | BOZMA | GÖNDERME | RED | DÜZELTME |
|---|---:|---:|---:|---:|---:|
| tail BERTurk | 91,1 | 87,1 | 97,9 | 91,0 | 45,7 |
| tail 128k | 91,6 | 87,5 | 97,9 | 90,7 | 45,2 |
| tail Legal | 91,9 | 88,9 | 98,2 | 91,2 | **51,8** |
| head BERTurk | 85,0 | 77,1 | 97,9 | 90,3 | 23,3 |
| head 128k | 85,5 | 78,0 | 97,7 | 90,3 | 26,7 |
| head Legal | 85,9 | 78,8 | 98,0 | 90,6 | **28,9** |

Kazancın büyük kısmı DÜZELTME'den (tail +6,6 puan, 128k'ya göre) ve BOZMA'dan (+1,4). Karışıklık matrisi (s42, tail, BERTurk'e göre): BOZMA → ONAMA hatası 54 → 45; DÜZELTME'de doğru 13 → 17 (43 karar).

**Değişmeyen**: Sadece künyeden ibaret 186 test kararında tail doğruluğu üç modelde de ~%83 (BERTurk 83,3, 128k 83,7, Legal 83,2); metinde bilgi yoksa hukuk ön eğitimi de yardım etmiyor. Diğer kararlarda 91,6 / 91,8 / 92,5.
BERTurk tail'in 30 hatalık örnekleminde (`hata_analizi.md`) Legal (3 seed) 90 tahminin 27'sini düzeltiyor; en az K4'te (maskeli kalıp cümle, 4/21), en çok K5–K6'da (7/15).

**Başlık iddiası için**: Pencere konumunun etkisi (7–8 puan) her üç modelde neredeyse aynı ve en büyük model farkının (~1,8) dört katı. Legal tail, TF-IDF son-300-kelime taban çizgisini (82,92) geçen tek model.
Dosyalar: `preds/legal_*`, `results/confusion_legal_s42.md`, `results/errors_legal_tail_s42.csv` (kategori sütunu boş, henüz okunmadı).
