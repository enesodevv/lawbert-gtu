# Confusion matrices: berturk, seed 42 (test, n=2262)

Rows are the true class, columns the predicted class.


## head-512 (macro-F1 74.82, accuracy 86.34)

| true \ predicted | ONAMA | BOZMA | GÖNDERME | RED | DÜZELTME | total |
|---|---:|---:|---:|---:|---:|---:|
| ONAMA | 662 | 80 | 6 | 15 | 2 | 765 |
| BOZMA | 91 | 444 | 4 | 13 | 2 | 554 |
| GÖNDERME | 0 | 7 | 463 | 6 | 0 | 476 |
| RED | 15 | 28 | 3 | 378 | 0 | 424 |
| DÜZELTME | 16 | 20 | 0 | 1 | 6 | 43 |

## tail-512 (macro-F1 82.42, accuracy 91.20)

| true \ predicted | ONAMA | BOZMA | GÖNDERME | RED | DÜZELTME | total |
|---|---:|---:|---:|---:|---:|---:|
| ONAMA | 719 | 27 | 6 | 12 | 1 | 765 |
| BOZMA | 54 | 483 | 6 | 9 | 2 | 554 |
| GÖNDERME | 0 | 3 | 468 | 5 | 0 | 476 |
| RED | 18 | 21 | 5 | 380 | 0 | 424 |
| DÜZELTME | 14 | 15 | 0 | 1 | 13 | 43 |
