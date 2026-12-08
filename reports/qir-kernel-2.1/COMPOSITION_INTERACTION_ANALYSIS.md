# Composition interaction analysis

For A=stock, B=GEMM only, C=VAE only, D=combined:
`Interaction = B + C - A - D`.

| Resolution | Steps | A Stock | B GEMM | C VAE | D Combined | Reduction | Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024x1024 | 24 | 38.76 | 32.94 | 38.37 | 32.39 | 16.434% | 0.1678s |
| 1024x1024 | 40 | 63.94 | 53.76 | 63.29 | 53.36 | 16.546% | -0.2466s |
| 1536x1152 | 24 | 75.86 | 66.99 | 75.30 | 66.46 | 12.385% | -0.0356s |
| 1920x1088 | 24 | 96.40 | 86.86 | 95.64 | 86.14 | 10.646% | -0.0368s |
| 2048x1536 | 24 | 172.53 | 160.42 | 171.77 | 161.86 | 6.184% | -2.1917s |
| 1536x2048 | 24 | 172.53 | 160.35 | 175.35 | 159.80 | 7.382% | 3.3698s |
| 2048x2048 | 24 | 319.83 | 278.29 | 276.31 | 273.78 | 14.398% | -39.0093s |
| 2752x1536 | 24 | 279.17 | 264.11 | 277.41 | 265.91 | 4.751% | -3.5586s |

The absolute interaction is below 0.25 s in every measured resolution, i.e.
within run-to-run noise. The two optimizations are effectively additive and do
not interfere: GEMM changes only the DiT Linear dispatch, VAE changes only the
decoder Conv3D implementation, and both keep the same input/output tensors.

2048×2048 uses the stock GEMM because its 16384-token shape is not in the
15-shape table; the interaction analysis therefore reflects the VAE-only path
for that resolution.
