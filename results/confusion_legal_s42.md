# Confusion matrices: legal, seed 42 (test, n=2262)

Rows are the true class, columns the predicted class.


## head-512 (macro-F1 76.03, accuracy 86.65)

| true \ predicted | ONAMA | BOZMA | GÖNDERME | RED | DÜZELTME | total |
|---|---:|---:|---:|---:|---:|---:|
| ONAMA | 670 | 76 | 3 | 14 | 2 | 765 |
| BOZMA | 90 | 444 | 3 | 13 | 4 | 554 |
| GÖNDERME | 0 | 7 | 463 | 6 | 0 | 476 |
| RED | 16 | 29 | 3 | 375 | 1 | 424 |
| DÜZELTME | 16 | 19 | 0 | 0 | 8 | 43 |

## tail-512 (macro-F1 84.37, accuracy 91.78)

| true \ predicted | ONAMA | BOZMA | GÖNDERME | RED | DÜZELTME | total |
|---|---:|---:|---:|---:|---:|---:|
| ONAMA | 717 | 29 | 2 | 14 | 3 | 765 |
| BOZMA | 45 | 496 | 3 | 8 | 2 | 554 |
| GÖNDERME | 0 | 6 | 464 | 6 | 0 | 476 |
| RED | 21 | 18 | 2 | 382 | 1 | 424 |
| DÜZELTME | 14 | 11 | 0 | 1 | 17 | 43 |
