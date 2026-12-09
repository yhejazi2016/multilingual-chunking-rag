## Results (article-level labels)

| system | miracl_ar ndcg@10 | miracl_ar recall@100 | miracl_fi ndcg@10 | miracl_fi recall@100 | miracl_en ndcg@10 | miracl_en recall@100 |
|---|---|---|---|---|---|---|
| dense:token | 0.821 | 1.000 | 0.995 | 1.000 | 1.000 | 1.000 |
| bm25:token | 0.701 | 1.000 | 0.947 | 1.000 | 0.913 | 1.000 |
| dense:token_title | 0.811 | 1.000 | 0.995 | 1.000 | 1.000 | 1.000 |
| dense:sentence | 0.792 | 1.000 | 0.995 | 1.000 | 1.000 | 1.000 |
| dense:late | 0.653 | 1.000 | 0.890 | 1.000 | 0.963 | 1.000 |
| dense:late+meanq | 0.513 | 1.000 | 0.604 | 1.000 | 0.898 | 1.000 |

queries per dataset: miracl_ar=10, miracl_fi=10, miracl_en=10

## Does the strategy ranking transfer? Kendall's tau-b vs miracl_en (ndcg@10, dense strategies)

- miracl_ar: tau = 0.71 (n = 4 strategies; with this few strategies tau is very coarse)
- miracl_fi: tau = 1.00 (n = 4 strategies; with this few strategies tau is very coarse)

## Paired randomization tests on ndcg@10 (Holm-corrected within each dataset)

**miracl_ar**

- dense:sentence - dense:late: diff = +0.139, p_holm = 0.831
- dense:token_title - dense:late: diff = +0.159, p_holm = 0.831
- dense:token - dense:late: diff = +0.168, p_holm = 0.831
- dense:token - dense:token_title: diff = +0.010, p_holm = 1.000
- dense:token_title - dense:sentence: diff = +0.020, p_holm = 1.000
- dense:token - dense:sentence: diff = +0.029, p_holm = 1.000

**miracl_fi**

- dense:token - dense:late: diff = +0.105, p_holm = 0.717
- dense:token_title - dense:late: diff = +0.105, p_holm = 0.717
- dense:sentence - dense:late: diff = +0.105, p_holm = 0.717
- dense:token - dense:token_title: diff = +0.000, p_holm = 1.000
- dense:token - dense:sentence: diff = +0.000, p_holm = 1.000
- dense:token_title - dense:sentence: diff = +0.000, p_holm = 1.000

**miracl_en**

- dense:token - dense:token_title: diff = +0.000, p_holm = 1.000
- dense:token - dense:sentence: diff = +0.000, p_holm = 1.000
- dense:token - dense:late: diff = +0.037, p_holm = 1.000
- dense:token_title - dense:sentence: diff = +0.000, p_holm = 1.000
- dense:token_title - dense:late: diff = +0.037, p_holm = 1.000
- dense:sentence - dense:late: diff = +0.037, p_holm = 1.000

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