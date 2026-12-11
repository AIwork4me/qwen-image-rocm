# FP8 container header audit

The FP8 container is 17,266,532,352 bytes. Only the first 4 MiB were fetched (HTTP 206),
then the file was extended as a sparse file to the declared size so rad-info could read
the header, directory and metadata.

This is a HEADER-ONLY audit. The body is zeros; no inference, no weight validation, and no
claim that the file is usable. It confirms:
- format RAD2, 16.08 GiB, architecture qwenimage21;
- recipe: fp8_e4m3 block=128x128 scale=bf16 for TE and DiT linears; VAE bf16;
- created by rad-convert Oct 13 2026 from Qwen/Qwen-Image-2.1.

Radiance 2.9.0's README refuses legacy block-FP8 containers at startup. The engine could not
be started here (missing /dev/kfd), so the refusal itself was not executed end to end.