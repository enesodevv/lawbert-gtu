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
