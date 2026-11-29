"""Double-word FFT (trnfft#172), CPU: error-free building blocks, twiddles,
plan and layout, accuracy against mpmath, determinism, and the
``precision="dw"`` route. The kernel's own checks (MLIR verify, simulator
bitwise) are in ``test_dw_nki.py``; device checks in ``test_dw_neuron.py``."""

from __future__ import annotations

import math
from fractions import Fraction

import mpmath
import numpy as np
import pytest
import torch

import trnfft
from trnfft import dw
from trnfft.complex import ComplexTensor
from trnfft.fft_core import fft_core
from trnfft.nki import dw_fft as K

O = dw._TorchOps()
SIZES = [1 << m for m in range(1, 13)]
# Mixed radix 2^a 3^b 5^c: the accuracy sizes of the DFT exemplar's boxes
# (144, 180) and their neighbours, plus pure radix-3 / radix-5 lengths.
MIXED = [3, 5, 6, 9, 10, 12, 15, 25, 36, 125, 144, 180, 240, 243, 360, 1000, 3125, 4000]


def _f32(rng, shape, spread=8):
    x = rng.standard_normal(shape) * 2.0 ** rng.integers(-spread, spread, shape)
    return torch.from_numpy(x.astype(np.float32))


def _exact(t):
    return [Fraction(float(v)) for v in t.flatten().tolist()]


def _bits_equal(a, b):
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


# ── Error-free transformations ───────────────────────────────────────────────


class TestEFT:
    def test_two_sum_and_two_diff_exact(self):
        rng = np.random.default_rng(1)
        a, b = _f32(rng, 4000, 30), _f32(rng, 4000, 30)
        s, e = dw._two_sum(O, a, b)
        for x, y, u, v in zip(_exact(a), _exact(b), _exact(s), _exact(e), strict=True):
            assert u + v == x + y
        d, f = dw._two_diff(O, a, b)
        s2, e2 = dw._two_sum(O, a, -b)
        assert _bits_equal(d, s2) and _bits_equal(f, e2)  # TwoSum(a, -b) bit for bit

    def test_split_and_two_prod_exact(self):
        rng = np.random.default_rng(2)
        a, b = _f32(rng, 4000, 40), _f32(rng, 4000, 40)
        h, l = dw._split(O, a)
        assert torch.equal(h + l, a)
        ah, bh = dw._split(O, a), dw._split(O, b)
        z = torch.zeros_like(a)
        p, e = dw._dw_mul(O, (a, z), ah, (b, z), bh)  # lo = 0: TwoProd then FastTwoSum
        for x, y, u, v in zip(_exact(a), _exact(b), _exact(p), _exact(e), strict=True):
            assert u + v == x * y

    @pytest.mark.parametrize("mode", dw.ADD_MODES)
    def test_dw_add_sub_mul_error_bounds(self, mode):
        rng = np.random.default_rng(3)
        x = dw.split_fp64(torch.from_numpy(rng.standard_normal(3000)))
        y = dw.split_fp64(torch.from_numpy(rng.standard_normal(3000)))
        X = [a + b for a, b in zip(_exact(x[0]), _exact(x[1]), strict=True)]
        Y = [a + b for a, b in zip(_exact(y[0]), _exact(y[1]), strict=True)]
        s = dw._dw_add(O, x, y, mode)
        d = dw._dw_sub(O, x, y, mode)
        m = dw._dw_mul(O, x, dw._split(O, x[0]), y, dw._split(O, y[0]))
        # Joldes et al. 2017: accurate add 3u^2 + 13u^3, DWTimesDW (no FMA) 7u^2;
        # sloppy add is unbounded under cancellation, so bound it by |x| + |y|.
        u2 = Fraction(1, 2**48)
        for i in range(3000):
            for got, exact, scale, bound in (
                (s, X[i] + Y[i], abs(X[i]) + abs(Y[i]), 4 * u2),
                (d, X[i] - Y[i], abs(X[i]) + abs(Y[i]), 4 * u2),
                (m, X[i] * Y[i], abs(X[i] * Y[i]), 8 * u2),
            ):
                v = Fraction(float(got[0][i])) + Fraction(float(got[1][i]))
                ref = scale if (mode == "sloppy" and got is not m) else abs(exact)
                assert abs(v - exact) <= bound * ref
                # normalised: |lo| <= ulp32(hi) / 2
                assert abs(float(got[1][i])) <= float(np.spacing(np.abs(got[0][i].numpy()))) / 2

    def test_dw_mulc_is_dw_mul_by_the_constant(self):
        """The constant product (immediates) gives the bits of DWTimesDW with
        the constant as a tensor operand, within the DWTimesDW bound."""
        rng = np.random.default_rng(6)
        x = dw.split_fp64(
            torch.from_numpy(rng.standard_normal(3000) * 2.0 ** rng.integers(-30, 30, 3000))
        )
        xs = dw._split(O, x[0])
        X = [a + b for a, b in zip(_exact(x[0]), _exact(x[1]), strict=True)]
        for c in dw._RC.values():
            got = dw._dw_mulc(O, x, xs, c)
            hi, lo, sh, sl = (torch.full_like(x[0], v) for v in c)
            ref = dw._dw_mul(O, x, xs, (hi, lo), (sh, sl))
            assert _bits_equal(got[0], ref[0]) and _bits_equal(got[1], ref[1])
            C = Fraction(c.hi) + Fraction(c.lo)
            for i in range(0, 3000, 7):
                v = Fraction(float(got[0][i])) + Fraction(float(got[1][i]))
                assert abs(v - X[i] * C) <= 8 * Fraction(1, 2**48) * abs(X[i] * C)

    def test_dw_sub_is_add_of_negation(self):
        rng = np.random.default_rng(4)
        x = dw.split_fp64(torch.from_numpy(rng.standard_normal(2000)))
        y = dw.split_fp64(torch.from_numpy(rng.standard_normal(2000)))
        for mode in dw.ADD_MODES:
            a = dw._dw_sub(O, x, y, mode)
            b = dw._dw_add(O, x, (-y[0], -y[1]), mode)
            assert _bits_equal(a[0], b[0]) and _bits_equal(a[1], b[1])

    def test_matches_trnblas_fp64(self):
        """Vendored primitives give the bits of trnblas.fp64 (when installed)."""
        F = pytest.importorskip("trnblas.fp64")
        rng = np.random.default_rng(5)
        x = dw.split_fp64(torch.from_numpy(rng.standard_normal(2000)))
        y = dw.split_fp64(torch.from_numpy(rng.standard_normal(2000)))
        pairs = (
            (dw._dw_add(O, x, y, "accurate"), F.ff_add(x, y)),
            (dw._dw_add(O, x, y, "sloppy"), F.ff_add_sloppy(x, y)),
            (dw._dw_mul(O, x, dw._split(O, x[0]), y, dw._split(O, y[0])), F.ff_mul(x, y)),
            (dw._two_sum(O, x[0], y[0]), F.two_sum(x[0], y[0])),
        )
        for ours, theirs in pairs:
            assert _bits_equal(ours[0], theirs[0]) and _bits_equal(ours[1], theirs[1])


# ── Twiddles, plan, layout ───────────────────────────────────────────────────


class TestTables:
    @pytest.mark.parametrize("n", SIZES + MIXED)
    def test_plan(self, n):
        st = dw.plan(n)
        assert math.prod(s.R for s in st) == n
        assert all(s.R * s.Ns * s.G == n for s in st)
        a = dw.factor(n)[0]
        assert st[0].Ns == 1 and (st[0].R == 2) == (a % 2 == 1)
        rs = [s.R for s in st]
        assert rs == sorted(rs, key=(2, 4, 3, 5).index)  # 2, then 4s, then 3s, then 5s
        offs = [s.off for s in st if s.Ns > 1]
        used = sum(4 * (s.R - 1) * s.Ns for s in st if s.Ns > 1)
        assert offs == sorted(offs) and used < dw.table_size(n) == 4 * n

    def test_supported_sizes(self):
        ok = [n for n in range(1, 5000) if dw.supported(n)]
        assert len(ok) == 136 and ok[0] == 2 and ok[-1] == 4096
        assert {144, 180, 3, 5, 4000} <= set(ok)
        assert dw.radices(144) == [4, 4, 3, 3] and dw.radices(180) == [4, 3, 3, 5]

    @pytest.mark.parametrize("n", [0, 1, 7, 14, 49, 97, 4097, 4374, 8192])
    def test_unsupported(self, n):
        assert not dw.supported(n)
        with pytest.raises(ValueError):
            dw.plan(n)

    def test_cis_any_length(self):
        """Lengths that are not multiples of 4 (the radix-3 / radix-5 stages):
        accurate, exact at the axes, conjugate-symmetric bit for bit."""
        for N in (3, 5, 6, 9, 10, 12, 15, 25, 45, 75, 144, 180, 375):
            j = np.arange(N)
            c, s = dw._cis(j, N)
            with mpmath.workprec(120):
                for k in range(N):
                    ang = 2 * mpmath.pi * k / N
                    assert abs(c[k] - mpmath.cos(ang)) <= 2**-52
                    assert abs(s[k] - mpmath.sin(ang)) <= 2**-52
            assert (c[0], s[0]) == (1, 0)
            assert np.array_equal(c[1:], c[1:][::-1]) and np.array_equal(s[1:], -s[1:][::-1])
            assert not np.signbit(c[c == 0]).any() and not np.signbit(s[s == 0]).any()
            if N % 2 == 0:
                assert (c[N // 2], s[N // 2]) == (-1, 0)

    def test_radix_constants(self):
        """The butterfly constants are the exact double-word splits of the
        float64 values (within u_dw of the true constant) with an exact
        Veltkamp split of hi into two 12-bit halves."""
        exact = {
            "s3": mpmath.sin(2 * mpmath.pi / 3),
            "c51": mpmath.cos(2 * mpmath.pi / 5),
            "c52": mpmath.cos(4 * mpmath.pi / 5),
            "s51": mpmath.sin(2 * mpmath.pi / 5),
            "s52": mpmath.sin(4 * mpmath.pi / 5),
        }
        assert set(dw._RC) == set(exact)
        for k, c in dw._RC.items():
            assert all(float(np.float32(v)) == v for v in c)  # fp32 immediates
            with mpmath.workprec(120):
                assert abs(mpmath.mpf(c.hi) + c.lo - exact[k]) <= 2**-49 * abs(exact[k])
            assert Fraction(c.sh) + Fraction(c.sl) == Fraction(c.hi)
            for h in (c.sh, c.sl):
                m, _ = math.frexp(h)
                assert (m * 2**12).is_integer()  # <= 12 significant bits
            assert abs(c.lo) <= float(np.spacing(np.float32(abs(c.hi)))) / 2

    def test_cis_exact_and_accurate(self):
        for N in (4, 8, 64, 4096, 16384):
            j = np.arange(N)
            c, s = dw._cis(j, N)
            with mpmath.workprec(120):
                for k in range(0, N, max(1, N // 257)):
                    ang = 2 * mpmath.pi * k / N
                    # libm plus the rounded angle: ~1 ulp, 16x under u_dw = 2^-48
                    assert abs(c[k] - mpmath.cos(ang)) <= 2**-52
                    assert abs(s[k] - mpmath.sin(ang)) <= 2**-52
            q = N // 4
            assert (c[0], s[0], c[q], s[q], c[2 * q], s[2 * q]) == (1, 0, 0, 1, -1, 0)
            assert np.array_equal(c[1:], c[1:][::-1]) and np.array_equal(s[1:], -s[1:][::-1])
            assert not np.signbit(c[c == 0]).any() and not np.signbit(s[s == 0]).any()
            # quarter-turn symmetry, bit for bit
            assert np.array_equal(c, np.roll(s, -q))
            if N >= 8:
                assert c[N // 8] == s[N // 8]

    @pytest.mark.parametrize("n", [8, 64, 4096, 12, 144, 180, 360, 4000])
    def test_table_is_split_of_fp64_twiddles(self, n):
        t = dw.twiddle_table(n)[0].numpy()
        w = dw.twiddles_fp64(n)
        off = 0
        for st in dw.plan(n):
            if st.Ns == 1:
                continue
            R1 = st.R - 1
            blk = t[st.off : st.off + 4 * R1 * st.Ns].reshape(R1, 4, st.Ns).astype(np.float64)
            ref = w[off : off + 2 * R1 * st.Ns].reshape(R1, 2, st.Ns)
            off += 2 * R1 * st.Ns
            with mpmath.workprec(80):  # against the exact twiddles, spot-checked
                for k in range(0, st.Ns, max(1, st.Ns // 7)):
                    z = mpmath.expjpi(-mpmath.mpf(2 * R1 * k) / (st.R * st.Ns))
                    assert abs(blk[R1 - 1, 0, k] + blk[R1 - 1, 2, k] - z.real) <= 2**-49
                    assert abs(blk[R1 - 1, 1, k] + blk[R1 - 1, 3, k] - z.imag) <= 2**-49
            for r in range(R1):
                for c, (h, lo) in enumerate(((0, 2), (1, 3))):
                    assert (np.abs(blk[r, h] + blk[r, lo] - ref[r, c]) <= 2**-49).all()
                    assert np.array_equal(blk[r, h], ref[r, c].astype(np.float32))

    @pytest.mark.parametrize("nprog", [1, 2])
    @pytest.mark.parametrize("B", [1, 2, 3, 127, 128, 129, 300, 1000, 5000])
    @pytest.mark.parametrize("n", [2, 4, 64, 512, 2048, 4096, 144, 180, 4000])
    def test_layout(self, n, B, nprog):
        Rb, P, NT = K.layout(B, n, nprog)
        assert Rb & (Rb - 1) == 0 and Rb * n <= max(n, K.F_TARGET)
        assert 1 <= P <= 128 and NT * P * Rb >= B
        assert NT * P * Rb - B < P * Rb * max(1, nprog)  # padding under one tile per program
        if nprog > 1 and -(-B // Rb) >= nprog:
            assert NT % nprog == 0
        assert P == 128 or NT * P <= 128  # no tile straddles partition row 128
        # the kernel's own tiling of the packed rows matches, and at LNC=2 the
        # programs split the tiles (no duplicated work) whenever M >= 2
        M = NT * P
        assert K.tiles(M, nprog) == (P, NT, nprog if M >= nprog else 1)
        F = Rb * n
        rc, gc, kc = K.chunks(Rb, 1, F, K.chunk_width(F))
        assert rc * gc * kc <= K.chunk_width(F)

    @pytest.mark.parametrize("n", SIZES)
    def test_chunks_tile_every_stage(self, n):
        for F in {n, max(n, K.F_TARGET)}:
            Rb = F // n
            for st in dw.plan(n):
                rc, gc, kc = K.chunks(Rb, st.G, st.Ns, K.chunk_width(F))
                assert Rb % rc == 0 and st.G % gc == 0 and st.Ns % kc == 0
                assert rc * gc * kc <= K.chunk_width(F) and st.Ns // kc <= 4

    def test_chunks_every_supported_length(self):
        """Every 5-smooth length, at both F the layout produces: the chunks
        divide their extents, fit the chunk width and unroll at most 6 k
        ranges."""
        for n in (n for n in range(2, 4097) if dw.supported(n)):
            for F in {K.layout(B, n)[0] * n for B in (1, 10**6)}:
                Rb = F // n
                for st in dw.plan(n):
                    cw = K.chunk_width(F)
                    rc, gc, kc = K.chunks(Rb, st.G, st.Ns, cw)
                    assert Rb % rc == 0 and st.G % gc == 0 and st.Ns % kc == 0, (n, F, st)
                    assert rc * gc * kc <= cw and st.Ns // kc <= 6, (n, F, st)


# ── Accuracy against mpmath ──────────────────────────────────────────────────


def _mp_dft(row, prec=160):
    """Exact-enough DFT (unnormalised) of one row: a recursive mixed-radix
    mpmath FFT, smallest prime factor first."""
    with mpmath.workprec(prec):
        roots = {}

        def w(j, L):
            key = (j % L, L)
            if key not in roots:
                roots[key] = mpmath.expjpi(-mpmath.mpf(2 * (j % L)) / L)
            return roots[key]

        def rec(v):
            L = len(v)
            if L == 1:
                return v
            p = next(d for d in range(2, L + 1) if L % d == 0)
            m = L // p
            subs = [rec(v[r::p]) for r in range(p)]
            return [mpmath.fsum(w(r * k, L) * subs[r][k % m] for r in range(p)) for k in range(L)]

        return rec([mpmath.mpc(v.real, v.imag) for v in row])


def _bits(got, ref):
    with mpmath.workprec(160):
        num = mpmath.fsum(
            abs(mpmath.mpc(g.real, g.imag) - r) ** 2 for g, r in zip(got, ref, strict=True)
        )
        den = mpmath.fsum(abs(r) ** 2 for r in ref)
        return 99.0 if num == 0 else float(-mpmath.log(mpmath.sqrt(num / den), 2))


# Floors 1.2-2 bits under the measured CPU table (trnfft#172, worst of 8 rows):
# "accurate" 48.9 bits at N=4, 48.0 at N=8, 47.5 at N=4096; mixed radix 48.0
# at N=3, 47.7 at 144, 47.6 at 180, 47.5 at 360.
def _floor(n):
    return 47.0 - 0.1 * math.log2(n)


@pytest.mark.parametrize("mode", dw.ADD_MODES)
@pytest.mark.parametrize("n", [4, 16, 64, 256, 1024, 4096])
def test_accuracy_vs_mpmath(n, mode):
    rng = np.random.default_rng(n)
    x = rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n))
    d = dw.to_dw(torch.from_numpy(x))
    xe = d.to_complex128().numpy()  # hi + lo: exact in float64
    y = dw.fft_dw_raw(d, add=mode, backend="reference").to_complex128().numpy()
    host = torch.fft.fft(torch.from_numpy(xe)).numpy()
    for i in range(2):
        ref = _mp_dft(xe[i])
        b = _bits(y[i], ref)
        assert b >= _floor(n) - (0.5 if mode == "sloppy" else 0.0), (n, mode, b)
        assert b <= _bits(host[i], ref) + 0.5  # not better than fp64 (sanity of the metric)
        assert b >= _bits(host[i], ref) - 6.0  # measured: 4.1-5.1 bits under host fp64


# (n, rows): the exemplar sizes and the radix-3 / radix-5 building blocks,
# at a few batch sizes (rows are independent: test_rows_are_independent_bitwise).
MIXED_ACCURACY = [
    (3, 5),
    (5, 5),
    (9, 3),
    (12, 3),
    (15, 3),
    (36, 2),
    (144, 1),
    (144, 4),
    (180, 1),
    (180, 4),
    (240, 2),
    (360, 2),
]


@pytest.mark.parametrize("mode", dw.ADD_MODES)
@pytest.mark.parametrize("n,rows", MIXED_ACCURACY)
def test_mixed_radix_accuracy_vs_mpmath(n, rows, mode):
    """Correct bits per row against mpmath; within 1 bit of the power-of-two
    floor at the neighbouring sizes (measured: 47.7 at 144 and 47.6 at 180,
    against 47.9 at 128 and 47.8 at 256)."""
    rng = np.random.default_rng(1000 + n * rows)
    x = rng.standard_normal((rows, n)) + 1j * rng.standard_normal((rows, n))
    x *= 2.0 ** rng.integers(-30, 30, (rows, 1))
    d = dw.to_dw(torch.from_numpy(x))
    xe = d.to_complex128().numpy()
    y = dw.fft_dw_raw(d, add=mode, backend="reference").to_complex128().numpy()
    host = torch.fft.fft(torch.from_numpy(xe)).numpy()
    for i in range(rows):
        ref = _mp_dft(xe[i])
        b = _bits(y[i], ref)
        assert b >= _floor(n) - (0.5 if mode == "sloppy" else 0.0), (n, mode, i, b)
        assert _bits(host[i], ref) - 6.0 <= b <= _bits(host[i], ref) + 0.5


@pytest.mark.parametrize("n", SIZES + MIXED)
def test_matches_numpy_and_inverts(n):
    rng = np.random.default_rng(10 + n)
    x = rng.standard_normal((3, n)) + 1j * rng.standard_normal((3, n))
    X = dw.fft_dw(torch.from_numpy(x)).numpy()
    ref = np.fft.fft(x)
    assert np.abs(X - ref).max() <= 1e-13 * np.abs(ref).max()
    back = dw.fft_dw(torch.from_numpy(ref), inverse=True).numpy()
    assert np.abs(back - x).max() <= 1e-13 * np.abs(x).max()


def test_inverse_is_swapped_forward_bitwise():
    rng = np.random.default_rng(7)
    d = dw.to_dw(
        torch.from_numpy(rng.standard_normal((2, 256)) + 1j * rng.standard_normal((2, 256)))
    )
    inv = dw.fft_dw_raw(d, inverse=True, backend="reference")
    fwd = dw.reference_fft(d.swap()).swap()
    assert all(_bits_equal(a, b) for a, b in zip(inv, fwd, strict=True))


@pytest.mark.parametrize("n", [64, 144])
def test_special_inputs_exact(n):
    z = torch.zeros(n, dtype=torch.complex128)
    assert torch.equal(dw.fft_dw(z), z)
    imp = z.clone()
    imp[0] = 1
    assert torch.equal(dw.fft_dw(imp), torch.ones(n, dtype=torch.complex128))
    const = torch.ones(n, dtype=torch.complex128)
    exp = torch.zeros(n, dtype=torch.complex128)
    exp[0] = n
    assert torch.equal(dw.fft_dw(const), exp)


def test_overflow_raises():
    with pytest.raises(OverflowError):
        dw.fft_dw(torch.tensor([1e39, 0.0], dtype=torch.complex128))


# ── Determinism: one fixed order per n ───────────────────────────────────────


@pytest.mark.parametrize("mode", dw.ADD_MODES)
@pytest.mark.parametrize("n", [8, 512, 4096, 144, 180])
def test_rows_are_independent_bitwise(n, mode):
    """Each row's bits depend only on that row: batch size, position and the
    kernel layout (Rb, P, NT, padding, LNC split) cannot change them."""
    rng = np.random.default_rng(n)
    d = dw.to_dw(torch.from_numpy(rng.standard_normal((5, n)) + 1j * rng.standard_normal((5, n))))
    full = dw.reference_fft(d, mode)
    for i in (0, 3):
        one = dw.reference_fft(dw.DWComplex(*(t[i : i + 1] for t in d)), mode)
        assert all(_bits_equal(a[i : i + 1], b) for a, b in zip(full, one, strict=True))
    planes, B = K.pack(d, 2)
    assert B == 5 and planes[0].shape[1] % n == 0
    rows = dw.DWComplex(*(p.reshape(-1, n) for p in planes))
    padded = dw.reference_fft(rows, mode)
    assert all(_bits_equal(a, b[:5]) for a, b in zip(full, padded, strict=True))
    again = dw.reference_fft(d, mode)
    assert all(_bits_equal(a, b) for a, b in zip(full, again, strict=True))


# ── The precision="dw" route ─────────────────────────────────────────────────


@pytest.fixture
def pytorch_backend():
    prev = trnfft.get_backend()
    trnfft.set_backend("pytorch")
    yield
    trnfft.set_backend(prev)
    trnfft.set_precision("fast")


def test_precision_dw_float64(pytorch_backend):
    rng = np.random.default_rng(11)
    x = rng.standard_normal((4, 1024)) + 1j * rng.standard_normal((4, 1024))
    ct = ComplexTensor(torch.from_numpy(x.real.copy()), torch.from_numpy(x.imag.copy()))
    y = fft_core(ct, precision="dw")
    assert y.real.dtype == torch.float64
    ref = np.fft.fft(x)
    got = y.real.numpy() + 1j * y.imag.numpy()
    assert np.abs(got - ref).max() <= 1e-13 * np.abs(ref).max()
    trnfft.set_precision("dw")
    y2 = trnfft.fft(torch.from_numpy(x))
    assert torch.equal(y2.real, y.real) and torch.equal(y2.imag, y.imag)
    yi = trnfft.ifft(torch.from_numpy(ref))
    assert np.abs(yi.real.numpy() + 1j * yi.imag.numpy() - x).max() <= 1e-13


def test_precision_dw_float32_returns_float32(pytorch_backend):
    x = torch.randn(3, 256, generator=torch.Generator().manual_seed(0))
    y = fft_core(ComplexTensor(x, torch.zeros_like(x)), precision="dw")
    assert y.real.dtype == torch.float32
    ref = torch.fft.fft(x.double())
    assert torch.equal(y.real, ref.real.float()) or (y.real - ref.real.float()).abs().max() <= (
        ref.real.abs().max() * 2**-23
    )


@pytest.mark.parametrize("n", [7, 98, 4097])
def test_precision_dw_other_sizes_take_double(pytorch_backend, n):
    x = torch.randn(2, n, dtype=torch.float64)
    ct = ComplexTensor(x, torch.zeros_like(x))
    a = fft_core(ct, precision="dw")
    b = fft_core(ct, precision="double")
    assert torch.equal(a.real, b.real) and torch.equal(a.imag, b.imag)


@pytest.mark.parametrize("n", [144, 180])
def test_precision_dw_mixed_radix_route(pytorch_backend, n):
    """5-smooth sizes run the double-word FFT (no longer the host route)."""
    rng = np.random.default_rng(n)
    x = rng.standard_normal((3, n)) + 1j * rng.standard_normal((3, n))
    ct = ComplexTensor(torch.from_numpy(x.real.copy()), torch.from_numpy(x.imag.copy()))
    y = fft_core(ct, precision="dw")
    ref = dw.fft_dw(torch.from_numpy(x))
    assert torch.equal(y.real, ref.real) and torch.equal(y.imag, ref.imag)
    yi = fft_core(ComplexTensor(y.real, y.imag), inverse=True, precision="dw")
    assert np.abs(yi.real.numpy() + 1j * yi.imag.numpy() - x).max() <= 1e-13


def test_precision_dw_refuses_autograd(pytorch_backend):
    x = torch.randn(64, dtype=torch.float64, requires_grad=True)
    with pytest.raises(NotImplementedError):
        fft_core(ComplexTensor(x, torch.zeros_like(x)), precision="dw")
