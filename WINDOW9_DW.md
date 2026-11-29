# Window 9 (Trn2): mixed-radix double-word FFT on the device

This runbook validates `precision="dw"` at the plane-wave exemplar's sizes,
N = 144 = 2^4 3^2 and 180 = 2^2 3^2 5 (trnsci/trnfft#172, #149). The
power-of-two kernel was validated in window 8 (trnfft#173).

**What is new on the device.** The radix-3 and radix-5 butterflies apply
their constants as fp32 immediates of one-op `tensor_scalar` multiplies.
The only other `tensor_scalar` in the kernel was the Veltkamp constant 4097,
which window 8 could not have caught if it were mis-rounded (a split that is
off still gives the same final bits). E0 (trnsci/trnsci#169) found VectorE and
GpSimd `tensor_scalar` multiplies RN, and ScalarE RN except that it flushes
subnormals. Step 1 is the first device test of that path inside this kernel.

**Checked before the window (CPU, nki 0.7.0 and neuronx-cc 2.28.7631 in a
linux/amd64 container):**
- `nki.simulate` equals the CPU reference bit for bit at LNC=1 and LNC=2 for
  the 17 mixed sizes and the batch tails (`tests/test_dw_nki.py`), and at
  144 and 180 × B = 10^4.
- The MLIR verifies.
- NKI's SBUF allocator fits every one of the 124 non-power-of-two sizes at
  its largest layout without falling back to neuronx-cc allocation.
- A full NEFF compile passes for every kernel shape this runbook runs: 144
  and 180 at B = 1, 128, 10^4 and 10^5, at LNC 1 and 2, with accurate and
  sloppy addition, plus the split kernel.

**Rules.** Each step has a hard `timeout 19m`. If a step fails, record the
failure, then go on to the next step unless its notes say otherwise. Post
the results as a comment on the PR. Write logs to `~/w9/` and archive that
directory at the end.

## Step 0: setup (5 min)

```bash
mkdir -p ~/w9 && cd ~/w9
git clone -b feat-dw-mixed-radix https://github.com/trnsci/trnfft.git && cd trnfft
# activate the DLAMI PyTorch 2.14 / TorchNeuron venv used in window 8
pip install -e . --no-deps && pip install mpmath
python -c "import trnfft, nki; from trnfft import dw; print(trnfft.__file__, nki.__version__, dw.radices(144), dw.radices(180))"
neuron-ls | head -20
```

Expected: radices `[4, 4, 3, 3]` and `[4, 3, 3, 5]`. Record the versions of
neuronx-cc, torch-neuronx, nki and the runtime.

## Step 1: bitwise on the device at LNC=2 (two runs, about 10 min each)

```bash
NEURON_LOGICAL_NC_CONFIG=2 timeout 19m pytest tests/test_dw_neuron.py -v -m neuron -s -k mixed \
  2>&1 | tee ~/w9/s1_lnc2_mixed.log
```

The run has 41 tests:
- the kernel against the reference, bitwise, at N = 3, 5, 9, 12, 15, 36,
  144, 180, 240, 360, 3125 and 4000, for both kinds of addition;
- batch tails 144 × 1 / 1030 / 10000, 180 × 1 / 130 / 10000 and 360 × 129;
- the `test_lnc_digest_mixed` line;
- accuracy against mpmath on device output;
- `precision="dw"` on device tensors at 144 and 180 (the kernel route, not
  the host route);
- a forward + inverse chain that stays on the device.

**Pass:** 41/41. Then run the power-of-two regression, which is window 8's
37 tests unchanged:

```bash
NEURON_LOGICAL_NC_CONFIG=2 timeout 19m pytest tests/test_dw_neuron.py -v -m neuron -s -k "not mixed" \
  2>&1 | tee ~/w9/s1_lnc2_pow2.log
```

Its `test_lnc_digest` line must equal window 8's:
`720d64a95e78e017 e832b4e1171fd310 6af46b529262db28 b7a90b6a73fcba9c`.

**If the mixed bitwise tests fail:**
- **3 and 5 fail** (one stage, no twiddles): the constant multiplies are the
  cause. Record the size, the add mode and the first differing plane. Then
  compare one row on the host:

  ```python
  from trnfft import dw; from trnfft.nki import dw_fft as K; import torch
  x = dw.to_dw(torch.randn(128, 3, dtype=torch.complex128))
  got = [t.cpu() for t in K.run(x)]
  ref = dw.reference_fft(x)
  for g, r, nm in zip(got, ref, "re_hi re_lo im_hi im_lo".split()):
      d = (g.view(torch.int32) - r.view(torch.int32)).abs()
      print(nm, int((d > 0).sum()), int(d.max()))
  ```

  A 1-ulp difference on `re_hi`/`im_hi` points to a multiply that is not
  RN. A difference only in `lo` points to the error term.
- **3 and 5 pass, but larger sizes fail:** a twiddled radix-3 or radix-5
  stage is the cause, or the layout is.

In either case the power-of-two route is unaffected. Go on with steps 2
and 3 so the failure is characterised, and skip the bench for the failing
sizes.

## Step 2: LNC invariance (about 10 min)

```bash
NEURON_LOGICAL_NC_CONFIG=1 timeout 19m pytest tests/test_dw_neuron.py -v -m neuron -s -k mixed \
  2>&1 | tee ~/w9/s2_lnc1_mixed.log
grep -h "test_lnc_digest_mixed" ~/w9/s1_lnc2_mixed.log ~/w9/s2_lnc1_mixed.log
```

Use the same whole-chip slice or physical core as window 8's LNC=1 run.

**Pass:** 41/41, and the two `test_lnc_digest_mixed` lines are identical.
Each run also asserts that its digest equals the CPU digest.

## Step 3: accuracy table from device output (about 8 min)

```bash
NEURON_LOGICAL_NC_CONFIG=2 timeout 19m python scripts/dw_accuracy.py --backend nki --rows 8 \
  --sizes 3,5,9,12,15,36,144,180,240,360,128,256 | tee ~/w9/s3_accuracy_fwd.md
NEURON_LOGICAL_NC_CONFIG=2 timeout 10m python scripts/dw_accuracy.py --backend nki --rows 8 --inverse \
  --sizes 3,5,9,12,15,36,144,180,240,360 | tee ~/w9/s3_accuracy_inv.md
```

The seed is fixed. If step 1 passed, the dw columns must equal the CPU
table below digit for digit: the CPU and device results are the same bits,
and the other columns are host arms. This is the CPU table, from
`python scripts/dw_accuracy.py --rows 8 --sizes 3,4,5,8,9,12,15,16,32,36,64,128,144,180,240,256,360,512`
(worst of 8 rows):

| N | dw accurate | dw sloppy | host fp64 | fp32 torch |
|---|---|---|---|---|
| 3 | 48.0 | 48.0 | 52.8 | 23.8 |
| 5 | 48.3 | 48.3 | 52.9 | 23.5 |
| 9 | 47.6 | 48.1 | 52.5 | 23.3 |
| 12 | 48.3 | 48.2 | 52.7 | 23.6 |
| 15 | 48.1 | 48.2 | 52.3 | 23.5 |
| 36 | 48.2 | 48.0 | 52.0 | 23.3 |
| 128 | 47.9 | 47.8 | 52.2 | 23.1 |
| **144** | **47.7** | **47.6** | 52.0 | 23.0 |
| **180** | **47.6** | **47.5** | 52.1 | 23.1 |
| 240 | 47.6 | 47.6 | 52.0 | 23.1 |
| 256 | 47.8 | 47.7 | 52.3 | 23.2 |
| 360 | 47.5 | 47.5 | 52.1 | 23.0 |

The `--sizes` order of step 3 differs from this run, so the inputs differ
(one RNG stream). Compare against a CPU run of the same command without
`--backend nki`, which takes under a minute on the host:

```bash
python scripts/dw_accuracy.py --rows 8 --sizes 3,5,9,12,15,36,144,180,240,360,128,256 | tee ~/w9/s3_accuracy_cpu.md
diff <(cut -d'|' -f2-4 ~/w9/s3_accuracy_cpu.md) <(cut -d'|' -f2-4 ~/w9/s3_accuracy_fwd.md) && echo DEVICE_EQUALS_CPU
```

## Step 4: bench at LNC=2, accurate addition (4a about 6 min, 4b about 10 min)

Step 4 runs in two parts because the first call at B = 10^5 compiles the
kernel at that shape. In the container that took 1–4 min per kernel
(emulated x86; the device host should be faster), and this step compiles the
auto kernel, the split kernel and the fp32 Bluestein path.

```bash
NEURON_LOGICAL_NC_CONFIG=2 timeout 19m python scripts/bench_dw_fft.py --sizes 144,180 --points 0 \
  --batches 1,128,10000 --reps 20 --max-minutes 15 --json ~/w9/s4a_lnc2_acc.json \
  | tee ~/w9/s4a_lnc2_acc.md
NEURON_LOGICAL_NC_CONFIG=2 timeout 19m python scripts/bench_dw_fft.py --sizes 144,180 --points 0 \
  --batches 100000 --reps 10 --max-minutes 12 --json ~/w9/s4b_lnc2_acc.json \
  | tee ~/w9/s4b_lnc2_acc.md
```

If 4b skips 180 (it prints a "skipped" line), rerun it alone with
`--sizes 180`; add `--no-fp32` if the Bluestein arm was the slow part.

The arms are as in window 8:
- `dw kernel`: device-resident;
- `dw split`: VectorE + GpSimd;
- `dw e2e`: complex128 on the host in and out;
- host fp64 at 2 threads and at all threads;
- `host64 rt`: download, host fp64 FFT, upload;
- `fp32 dev`: "fast"; at 144 and 180 this is the Bluestein path, and an
  error there is caught and recorded as nan.

Every row also prints bits and checks that the result equals the reference
bitwise; at B = 10^5 the CPU reference takes about 20–60 s. `--max-minutes`
stops new rows from starting after that many minutes, and the script lists
any it skipped. Rerun skipped rows with `--batches <skipped>`.

**Expected,** from window 8's rate per operation (2.7–2.9 ns/pt at
N = 128–256 for 532–572 ops/pt):
- kernel at 144 (583 ops/pt): about 2.9–3.5 ns/pt;
- kernel at 180 (694 ops/pt): about 3.5–4.5 ns/pt;
- B = 10^5 × 180: about 60–80 ms;
- `kernel/rt` at B ≥ 10^4: about 0.2–0.5, as for the powers of two.

Smaller chunks at these sizes (288–480 elements per instruction, against
512) may cost 10–20 % more per operation. A number well outside these
ranges is worth a note.

## Step 5: bench at LNC=2, sloppy addition (about 8 min)

```bash
NEURON_LOGICAL_NC_CONFIG=2 timeout 19m python scripts/bench_dw_fft.py --sizes 144,180 --points 0 \
  --batches 1,128,10000,100000 --reps 20 --add sloppy --no-fp32 --max-minutes 15 \
  --json ~/w9/s5_lnc2_sloppy.json | tee ~/w9/s5_lnc2_sloppy.md
```

Sloppy addition has 31 % fewer operations at 144 and 29 % fewer at 180 (401
and 490 ops/pt), at a cost of 0.1 bits.

## Step 6: bench at LNC=1 (about 8 min)

```bash
NEURON_LOGICAL_NC_CONFIG=1 timeout 19m python scripts/bench_dw_fft.py --sizes 144,180 --points 0 \
  --batches 1,128,10000,100000 --reps 20 --no-split --no-fp32 --max-minutes 15 \
  --json ~/w9/s6_lnc1_acc.json | tee ~/w9/s6_lnc1_acc.md
```

**Expected:** about 1.9× slower than LNC=2 at B ≥ 10^4, and the same as
LNC=2 at B ≤ 128, as for the powers of two. The rows must also be bitwise.

## Step 7: record (5 min)

```bash
cd ~ && tar czf w9_dw_results.tgz w9/*.log w9/*.md w9/*.json
```

Post a comment on the PR with:
- versions;
- the step 1–2 pass counts and the two `test_lnc_digest_mixed` lines;
- the step 3 table, and whether the device equals the CPU;
- the bench tables from steps 4a, 4b, 5 and 6, with ns/pt, `kernel/rt`, `e2e/host64`
  and split against auto;
- the go/no-go below.

## Go/no-go for the exemplar sizes

| criterion | needed |
|---|---|
| bitwise against the CPU reference | every mixed test and every bench row, at LNC=1 and LNC=2 |
| LNC-invariant | identical `test_lnc_digest_mixed` lines |
| correct bits | ≥ 47 at 144 and 180 (CPU: 47.7 and 47.6), within 1 bit of 128 and 256 |
| device-resident speed | `kernel/rt` < 1 at B ≥ 10^4 for 144 and 180 |

If all four hold, `precision="dw"` serves the plane-wave exemplar's 1-D
passes on the device. The step-4 routing rule of #172 (route device-resident
input to `"dw"` when the batch is large) then extends to 144 and 180.
