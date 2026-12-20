# LawBERT

**Bir Türkçe encoder’ın uzun bir Yargıtay kararının hangi 512 token’ını okuduğu önemli mi, yoksa hukuk alanına özel bir model mi gerekli?**

GTÜ CSE 657 Doğal Dil İşleme · Takım 5 · TurkVerdict (TurkishLegalBench) üzerinde karar sonucu sınıflandırması: ONAMA, BOZMA, GÖNDERME, RED, DÜZELTME.

## Sonuçlar (test, 2.262 karar, macro-F1, 3 seed)

| Model | head-512 | tail-512 |
|---|---|---|
| BERTurk | 74,68 ± 0,44 (yayın: 75,3) | 82,56 ± 0,15 |
| BERT-TR-128k | 75,61 ± 0,92 (yayın: 79,4) | 82,59 ± 0,37 |
| BERTurk-Legal | **76,43 ± 0,35** | **84,39 ± 0,54** |

± seed’ler arası standart sapma. Pencere konumunun etkisi (tail − head, 7–8 puan) üç modelde de neredeyse aynı ve model farklarından çok büyük. BERTurk-Legal, tabanı BERT-TR-128k’ya göre tail’de +1,80 (eşli bootstrap %95 GA [+0,54, +3,14]), head’de +0,81 ([−0,79, +2,39], anlamlı değil); dev setinde ise tail’de 128k önde (84,75 vs 83,51).

Taban çizgileri: çoğunluk sınıfı 10,11 · TF-IDF + LR ilk 300 kelime 75,14 · son 300 kelime 82,92.
Veride sonuç ifadeleri `[MASK]` ile silinmiştir; tail-512 hükmün kendisini değil, ondan önceki gerekçeyi okur. Ayrıntılar: [docs/LOG.md](docs/LOG.md), [docs/hata_analizi.md](docs/hata_analizi.md).

## Klasör yapısı

```text
lawbert/
├── src/lawbert/            Python paketi
│   ├── config.py           klasörler, etiketler, modeller, eğitim ayarları
│   ├── data.py             veri bulma ve yükleme
│   ├── reading.py          okuma stratejileri: head / tail / ht
│   ├── metrics.py          macro-F1, sınıf bazında skor, seed özeti
│   ├── train.py            eğitim komutu          python -m lawbert.train
│   ├── score.py            skor komutu            python -m lawbert.score
│   ├── baselines.py        çoğunluk + TF-IDF      python -m lawbert.baselines
│   ├── analyze.py          veri analizi           python -m lawbert.analyze
│   └── errors.py           hata analizi           python -m lawbert.errors
├── scripts/
│   ├── download_data.sh    veriyi Zenodo’dan indirir
│   ├── make_results_pdf.py sonuç raporunu (LaTeX) preds/ dosyalarından üretir
│   └── tokenizer_probe.py  uncased modellerin tokenizer ayarını MLM ile doğrular
├── reports/                LawBERT_Sonuclar.pdf ve LaTeX kaynağı (reports/latex/)
├── notebooks/LawBERT_Colab.ipynb   Colab’da koşuların sırası
├── preds/                  test tahminleri (preds/dev/ dev tahminleri), her koşu bir dosya
├── results/                skor özeti, koşu günlüğü, karışıklık matrisleri, hata örneklemi
├── docs/                   deney günlüğü ve hata analizi
├── tests/                  birim testler
└── data/                   veri (git dışı, download_data.sh ile gelir)
```

## Kurulum

```bash
git clone <bu depo> lawbert && cd lawbert
pip install -r requirements.txt
pip install -e .
bash scripts/download_data.sh
```

`download_data.sh` veriyi `data/TurkVerdict/` altına indirir. Veri başka bir yerdeyse `LAWBERT_DATA=/veri/klasoru` ile gösterilebilir; Drive düzeninde (`NLP/lawbert` ile `NLP/TurkVerdict/TurkVerdict` yan yana) kendiliğinden bulunur.

## Kullanım

```bash
python -m lawbert.baselines                      # tek komutla baseline (GPU gerekmez, ~1 dk)
python -m lawbert.score --aggregate preds/       # kayıtlı tahminlerden sonuç tablosu -> results/results.json
python -m lawbert.errors                         # karışıklık matrisleri, dev skorları, 30 hatalık örneklem
python -m lawbert.analyze                        # token uzunlukları, [MASK] konumu
python scripts/make_results_pdf.py               # sonuç raporu -> reports/LawBERT_Sonuclar.pdf (tectonic gerekir)

# eğitim (GPU’lu makine ya da Colab T4; koşu başına ~25 dk)
python -m lawbert.train --model berturk --strategy tail --seed 42
python -m lawbert.train --model berturk --strategy tail --seed 42 --batch-size 4 --grad-accum 4   # 4 GB GPU
python -m lawbert.train --model berturk --strategy tail --seed 42 --max-train 500 --epochs 1 --out preds_smoke   # duman testi
python -m pytest                                 # testler
```

Her eğitim koşusu `preds/<model>_<strateji>_s<seed>.jsonl` (test), `preds/dev/…` (dev) dosyalarını yazar ve `results/run_log.jsonl`’a bir satır ekler. Modeller: `berturk`, `bert128k`, `legal` ya da bir Hugging Face adı. Stratejiler: `head`, `tail`, `ht` (ilk 255 + son 255 token).

Colab’da: `notebooks/LawBERT_Colab.ipynb`’i aç, hücreleri sırayla çalıştır. Bitmiş koşular atlanır.

## Notlar

- **Ayarlar yazarlarınkiyle aynı:** lr 2e-5, efektif batch 16, 3 epoch, weight decay 0,01, en iyi model dev macro-F1’e göre seçilir.
- **Metrik:** macro-F1 5 sınıf üzerinden (DÜŞME’nin testte örneği yok). `authors-style` sütunu yazarların hesabıdır.
- **TF-IDF baseline’ı scikit-learn sürümüne duyarlı:** Takımın sayıları Colab ortamından. scikit-learn 1.10 ile tail 82,88, head 75,27 çıkıyor; çoğunluk sınıfı değişmiyor.
- **Depoda olmayanlar:** veri (lisans ve boyut) ve model ağırlıkları (`ckpt/`, koşu başına ~1,3 GB; `lawbert.train` ile yeniden üretilir).
- **Eski dosya adları:** `train.py` → `python -m lawbert.train`, `score.py` → `lawbert.score`, `baselines.py` → `lawbert.baselines`, `analyze_data.py` → `lawbert.analyze`, `error_analysis.py` → `lawbert.errors`, `common.py` → `config.py` + `data.py` + `reading.py`.

## Kaynaklar

- Veri: Erkan & Yozgatlıgil (2026), TurkishLegalBench, Zenodo, DOI [10.5281/zenodo.20680163](https://doi.org/10.5281/zenodo.20680163), CC BY-NC-SA 4.0.
- Yazarların kodu: <https://github.com/mrkn7/TurkishLegalBench>
