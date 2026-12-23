# Confusion matrices: bert128k, seed 42 (test, n=2262)

Rows are the true class, columns the predicted class.


## head-512 (macro-F1 74.71, accuracy 86.21)

| true \ predicted | ONAMA | BOZMA | GÖNDERME | RED | DÜZELTME | total |
|---|---:|---:|---:|---:|---:|---:|
| ONAMA | 691 | 55 | 2 | 16 | 1 | 765 |
| BOZMA | 116 | 416 | 6 | 15 | 1 | 554 |
| GÖNDERME | 0 | 8 | 457 | 11 | 0 | 476 |
| RED | 16 | 27 | 1 | 380 | 0 | 424 |
| DÜZELTME | 19 | 18 | 0 | 0 | 6 | 43 |

## tail-512 (macro-F1 82.75, accuracy 90.94)

| true \ predicted | ONAMA | BOZMA | GÖNDERME | RED | DÜZELTME | total |
|---|---:|---:|---:|---:|---:|---:|
| ONAMA | 711 | 34 | 3 | 16 | 1 | 765 |
| BOZMA | 49 | 486 | 3 | 11 | 5 | 554 |
| GÖNDERME | 0 | 3 | 465 | 8 | 0 | 476 |
| RED | 16 | 22 | 6 | 380 | 0 | 424 |
| DÜZELTME | 12 | 14 | 1 | 1 | 15 | 43 |
