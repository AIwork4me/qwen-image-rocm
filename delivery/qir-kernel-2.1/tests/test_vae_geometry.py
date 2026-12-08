from src.vae_dispatch import check_geometry

BASE = dict(
    platform_linux=True,
    hip=True,
    device_type="cuda",
    input_ndim=5,
    weight_ndim=5,
    input_t=1,
    weight_t=1,
    padding=(0, 1, 1),
    padding_mode="zeros",
    input_dtype="torch.bfloat16",
    weight_dtype="torch.bfloat16",
    quantized=False,
    training=False,
    extra_args=False,
    extra_kwargs=False,
)


def test_singleton_bf16_is_eligible():
    ok, why = check_geometry(**BASE)
    assert ok and why == "OK_SINGLETON_BF16"


def test_temporal_multiframe_is_not_eligible():
    ok, why = check_geometry(**{**BASE, "input_t": 2})
    assert not ok and why == "INPUT_T_NOT_1"


def test_temporal_padding_is_not_eligible():
    ok, why = check_geometry(**{**BASE, "padding": (1, 1, 1)})
    assert not ok and why == "TEMPORAL_PADDING_NONZERO"


def test_quantized_weight_falls_back():
    ok, why = check_geometry(**{**BASE, "quantized": True})
    assert not ok and why == "QUANTIZED_WEIGHT"


def test_fp16_is_not_product_admitted():
    ok, why = check_geometry(
        **{**BASE, "input_dtype": "torch.float16", "weight_dtype": "torch.float16"}
    )
    assert not ok and why == "DTYPE_NOT_BF16_PRODUCT"


def test_geometry_equivalence_is_not_bf16_only():
    # The mathematical path exists for fp16 too; product policy rejects it above.
    ok, why = check_geometry(
        **{**BASE, "input_dtype": "torch.float64", "weight_dtype": "torch.float64"}
    )
    assert not ok and why == "DTYPE_NOT_BF16_PRODUCT"
