## Results (chunk-level labels)

| system | miracl_ar ndcg@10 | miracl_ar recall@100 | miracl_fi ndcg@10 | miracl_fi recall@100 | miracl_en ndcg@10 | miracl_en recall@100 |
|---|---|---|---|---|---|---|
| dense:token | 0.731 | 1.000 | 0.798 | 1.000 | 0.805 | 1.000 |
| bm25:token | 0.577 | 0.900 | 0.655 | 0.950 | 0.535 | 1.000 |
| dense:token_title | 0.714 | 1.000 | 0.837 | 1.000 | 0.795 | 1.000 |
| dense:sentence | 0.723 | 1.000 | 0.860 | 1.000 | 0.835 | 1.000 |
| dense:late | 0.491 | 0.883 | 0.654 | 1.000 | 0.269 | 1.000 |
| dense:late+meanq | 0.458 | 0.750 | 0.409 | 0.817 | 0.285 | 1.000 |

queries per dataset: miracl_ar=10, miracl_fi=10, miracl_en=10

## Does the strategy ranking transfer? Kendall's tau-b vs miracl_en (ndcg@10, dense strategies)

- miracl_ar: tau = 0.67 (n = 4 strategies; with this few strategies tau is very coarse)
- miracl_fi: tau = 0.67 (n = 4 strategies; with this few strategies tau is very coarse)

## Paired randomization tests on ndcg@10 (Holm-corrected within each dataset)

**miracl_ar**

- dense:sentence - dense:late: diff = +0.231, p_holm = 0.241
- dense:token_title - dense:late: diff = +0.223, p_holm = 0.242
- dense:token - dense:late: diff = +0.239, p_holm = 0.260
- dense:token - dense:token_title: diff = +0.017, p_holm = 1.000
- dense:token_title - dense:sentence: diff = -0.009, p_holm = 1.000
- dense:token - dense:sentence: diff = +0.008, p_holm = 1.000

**miracl_fi**

- dense:sentence - dense:late: diff = +0.206, p_holm = 0.290
- dense:token_title - dense:late: diff = +0.182, p_holm = 0.379
- dense:token - dense:late: diff = +0.144, p_holm = 0.466
- dense:token - dense:sentence: diff = -0.062, p_holm = 0.561
- dense:token - dense:token_title: diff = -0.038, p_holm = 1.000
- dense:token_title - dense:sentence: diff = -0.023, p_holm = 1.000

**miracl_en**

- dense:sentence - dense:late: diff = +0.566, p_holm = 0.037
- dense:token - dense:late: diff = +0.537, p_holm = 0.038
- dense:token_title - dense:late: diff = +0.527, p_holm = 0.038
- dense:token - dense:sentence: diff = -0.029, p_holm = 1.000
- dense:token_title - dense:sentence: diff = -0.039, p_holm = 1.000
- dense:token - dense:token_title: diff = +0.010, p_holm = 1.000

## Sanity checks (label projection and chunk lengths)

| dataset | chunker | size | chunks | tokens mean [p10, p90] | gold spans projected |
|---|---|---|---|---|---|
| miracl_ar | token | 256 | 991 | 248 [256, 257] | 100.0% |
| miracl_ar | token_title | 256 | 991 | 248 [256, 257] | 100.0% |
| miracl_ar | sentence | 256 | 1034 | 215 [164, 253] | 100.0% |
| miracl_ar | late | 256 | 991 | 248 [256, 257] | 100.0% |
| miracl_fi | token | 256 | 771 | 236 [154, 257] | 100.0% |
| miracl_fi | token_title | 256 | 771 | 236 [154, 257] | 100.0% |
| miracl_fi | sentence | 256 | 750 | 221 [154, 253] | 100.0% |
| miracl_fi | late | 256 | 771 | 236 [154, 257] | 100.0% |
| miracl_en | token | 256 | 838 | 252 [256, 257] | 100.0% |
| miracl_en | token_title | 256 | 838 | 252 [256, 257] | 100.0% |
| miracl_en | sentence | 256 | 821 | 233 [212, 253] | 100.0% |
| miracl_en | late | 256 | 838 | 252 [256, 257] | 100.0% |