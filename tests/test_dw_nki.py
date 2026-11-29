"""Double-word FFT kernel on CPU (trnfft#172): MLIR verification at trn2
LNC=1 and LNC=2 (``source_to_mlir(...).verify()``, which ``nki.simulate``
does not run), NKI's SBUF allocation without fallback (MLIR -> BIR), and
``nki.simulate`` runs that must equal the CPU reference
``dw.reference_fft`` bit for bit at LNC=1 and LNC=2, over sizes 2..4096
(powers of two and mixed radix 2^a 3^b 5^c) and batch tails. Needs the
``nki`` wheel (Linux x86_64); no device, no neuronx-cc."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.nki_simulator

from trnfft import dw  # noqa: E402
from trnfft.nki import dw_fft as K  # noqa: E402

try:
    from nki.compiler.frontend import FrontendKind, source_to_mlir
except ImportError:
    source_to_mlir = None

try:  # MLIR -> BIR, NKI's own SBUF allocation included (no neuronx-cc)
    from nki.compiler.ncc_driver import CompileOptions
    from nki.framework.compiled import compile_kernel_to_nir
except ImportError:
    compile_kernel_to_nir = None


@pytest.fixture(autouse=True)
def _nki_available():
    if not K.HAS_NKI or source_to_mlir is None:
        pytest.skip("nki (with nki.compiler.frontend) not importable on this host")


def _dw_input(B, n, seed):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((B, n)) + 1j * rng.standard_normal((B, n))
    x *= 2.0 ** rng.integers(-20, 20, (B, 1))
    return dw.to_dw(torch.from_numpy(x))


def _bitwise(a: dw.DWComplex, b: dw.DWComplex) -> bool:
    return all(
        torch.equal(p.contiguous().view(torch.int32), q.contiguous().view(torch.int32))
        for p, q in zip(a, b, strict=True)
    )


# (n, B): every size at a small batch; Rb > 1 rows per partition, several
# tiles, partial partitions and the LNC=2 split at the larger batches.
# Mixed-radix lengths: radix 3 and 5 alone and first (Ns = 1), after radix
# 2 and 4 (twiddled), the exemplar's 144 = 4 4 3 3 and 180 = 4 3 3 5, and
# 3125 / 4000 (F > 2048: radix-5 stages at the narrowed chunk width, 8 k
# ranges at 4000).
MIXED = [3, 5, 6, 9, 10, 12, 15, 25, 36, 45, 60, 144, 180, 240, 360, 3125, 4000]

VERIFY_CASES = (
    [(1 << m, 3) for m in range(1, 13)]
    + [(n, 3) for n in MIXED]
    + [
        (64, 4096),  # Rb = 32, F = 2048
        (256, 1000),  # Rb = 8, padded
        (1024, 300),  # Rb = 2, NT > 1
        (4096, 256),  # F = 4096, CW = 256, NT = 2
        (144, 2000),  # Rb = 8, F = 1152, NT = 2
        (180, 10000),  # Rb = 8, F = 1440, NT = 10
    ]
)


KERNELS = sorted(K.KERNEL_NAMES)  # (add, engines)


def test_every_dw_kernel_is_listed():
    names = {k for k in vars(K) if k.startswith("dw_fft_") and k.endswith("_kernel")}
    assert names == set(K.KERNEL_NAMES.values())


@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("variant", KERNELS, ids="-".join)
@pytest.mark.parametrize("n,B", VERIFY_CASES, ids=lambda v: str(v))
def test_dw_kernel_mlir_verifies(n, B, variant, lnc):
    if variant != ("accurate", "auto") and B != 3 and n != 4096:
        pytest.skip("other variants: every size at B = 3, plus N = 4096 at B = 256")
    planes, _ = K.pack(dw.to_dw(torch.zeros(B, n, dtype=torch.complex128)), lnc)
    source_to_mlir(
        K.kernel(*variant),
        *[p.numpy() for p in planes],
        dw.twiddle_table(n).numpy(),
        target="trn2",
        lnc=lnc,
        frontend=FrontendKind.TRACER,
    ).verify()


# (n, B, lnc): the largest F of the exemplar sizes, and the lengths with the
# most SBUF per partition (F > 3000: radix 5 at Ns = 625..810, radix 3 at
# Ns = 1296); 4096 x 256 is the power-of-two configuration the device ran.
ALLOC_CASES = [
    (4096, 256, 2),
    (144, 10000, 1),
    (144, 10000, 2),
    (180, 10000, 1),
    (180, 10000, 2),
    (360, 1000, 2),
    (2000, 300, 2),
    (3125, 300, 2),
    (3888, 300, 2),
    (4000, 300, 2),
    (4050, 300, 2),
]


@pytest.mark.parametrize("n,B,lnc", ALLOC_CASES, ids=lambda v: str(v))
def test_dw_kernel_allocates_in_sbuf(n, B, lnc, tmp_path):
    """The MLIR -> BIR pipeline with NKI's SBUF allocator and no fallback to
    neuronx-cc allocation: an over-full SBUF is an error here (checked with
    an oversized chunk width), so every case fits on the device. The radix-5
    butterfly has the most live temporaries (32 chunk tiles; radix 4: 24)."""
    if compile_kernel_to_nir is None:
        pytest.skip("nki.framework.compiled.compile_kernel_to_nir not importable")
    planes, _ = K.pack(dw.to_dw(torch.zeros(B, n, dtype=torch.complex128)), lnc)
    names = ("xrh", "xrl", "xih", "xil", "tw")
    arrays = [p.numpy() for p in planes] + [dw.twiddle_table(n).numpy()]
    opts = CompileOptions(
        target="trn2", lnc=lnc, nki_alloc_fallback=False, output_path=str(tmp_path / "k.neff")
    )
    compile_kernel_to_nir(
        K.kernel(),
        inputs=dict(zip(names, arrays, strict=True)),
        compile_opts=opts,
        enable_cache=False,
    )


# (2048, 129), (2048, 200) and (256, 1030) need more than 128 partition rows:
# 128-row tiles (see dw_fft.layout on why no tile straddles row 128).
SIM_CASES = (
    [(1 << m, 3) for m in range(1, 13)]
    + [(n, 3) for n in MIXED]
    + [
        (16, 300),
        (512, 130),
        (2048, 129),
        (2048, 200),
        (256, 1030),
        (144, 300),  # Rb = 4, padded
        (180, 130),  # Rb = 2
        (144, 1030),  # 129 partition rows: two 128-row tiles
        (180, 1100),
        (360, 129),
    ]
)
SUBSET = (2, 4, 8, 512, 4096, 3, 5, 144, 180)  # sizes the other variants run


@pytest.mark.parametrize("lnc", ["1", "2"])
@pytest.mark.parametrize("variant", KERNELS, ids="-".join)
@pytest.mark.parametrize("n,B", SIM_CASES, ids=lambda v: str(v))
def test_dw_kernel_equals_reference_bitwise(n, B, variant, lnc, monkeypatch):
    add, engines = variant
    if variant != ("accurate", "auto") and (B != 3 or n not in SUBSET):
        pytest.skip("other variants: a subset of sizes (the butterfly code is shared)")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
    x = _dw_input(B, n, seed=n + B)
    got = K.run(x, add, simulate=True, engines=engines)
    assert _bitwise(got, dw.reference_fft(x, add))


def test_public_api_under_simulator(monkeypatch):
    """``fft_dw`` / ``precision="dw"`` route to ``nki.simulate`` under
    TRNFFT_USE_SIMULATOR with backend "nki", with the reference's bits."""
    import trnfft
    from trnfft.complex import ComplexTensor
    from trnfft.fft_core import fft_core
    from trnfft.nki import dispatch as D

    monkeypatch.setattr(D, "_USE_SIMULATOR", True)
    prev = trnfft.get_backend()
    trnfft.set_backend("nki")
    try:
        x = _dw_input(4, 256, seed=1)
        assert dw._backend(x, None) == "simulate"
        z = torch.complex(*(a.double() + b.double() for a, b in ((x[0], x[1]), (x[2], x[3]))))
        y = fft_core(ComplexTensor(z.real.contiguous(), z.imag.contiguous()), precision="dw")
        ref = dw.reference_fft(x).to_complex128()
        assert torch.equal(y.real, ref.real) and torch.equal(y.imag, ref.imag)
        yi = dw.fft_dw(z, inverse=True)
        refi = dw.fft_dw(z, inverse=True, backend="reference")
        assert torch.equal(yi, refi)
        x = _dw_input(3, 180, seed=2)  # mixed radix through the same route
        assert dw._backend(x, None) == "simulate"
        assert _bitwise(dw.fft_dw_raw(x), dw.reference_fft(x))
    finally:
        trnfft.set_backend(prev)
