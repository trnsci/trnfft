#!/usr/bin/env python
"""Compile check of the double-word FFT kernels (trnfft#172): every
(N, B, LNC, add, engines) shape a hardware-window step will launch, compiled
to a NEFF off the device, before any test runs.

Per shape: the NKI frontend (trace -> MLIR), the MLIR -> BIR pipeline with
NKI's SBUF allocator and no fallback to neuronx-cc allocation (an over-full
SBUF is an error), then neuronx-cc to a NEFF. Needs nki and neuronx-cc
(x86_64; the Trn2 DLAMI has both); no device.

Prints one line per shape (OK with the BIR and total seconds, or FAIL with
the error tail) and exits 1 if any shape failed. ``--max-minutes`` stops
starting new shapes after that much wall time; the skipped shapes are listed.

Usage:
  python scripts/dw_compile_check.py [--sizes 144,180] [--batches 1,128,10000,100000]
      [--lnc 1,2] [--add accurate,sloppy] [--split] [--jobs 4] [--max-minutes 17]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import itertools
import sys
import tempfile
import time


def compile_one(spec):
    n, B, lnc, add, engines = spec
    t = time.perf_counter()
    try:  # any failure (import, trace, allocation, neuronx-cc) is reported per shape
        import torch
        from nki.compiler.ncc_driver import CompileOptions, compile_bir_to_neff
        from nki.framework.compiled import compile_kernel_to_nir

        from trnfft import dw
        from trnfft.nki import dw_fft as K

        planes, _ = K.pack(dw.to_dw(torch.zeros(B, n, dtype=torch.complex128)), lnc)
        names = ("xrh", "xrl", "xih", "xil", "tw")
        arrays = [p.numpy() for p in planes] + [dw.twiddle_table(n).numpy()]
        opts = CompileOptions(
            target="trn2",
            lnc=lnc,
            nki_alloc_fallback=False,
            output_path=tempfile.mkdtemp(prefix="dwcc_") + "/k.neff",
        )
        bir = compile_kernel_to_nir(
            K.kernel(add, engines),
            inputs=dict(zip(names, arrays, strict=True)),
            compile_opts=opts,
            enable_cache=False,
        )
        t_bir = time.perf_counter() - t
        compile_bir_to_neff(
            opts,
            bir,
            input_arrays=[],
            argument_names=[s.name for s in bir.descriptor.input_specs],
            output_arg_names=[s.name for s in bir.descriptor.output_specs],
        )
        return spec, True, f"bir {t_bir:.0f}s total {time.perf_counter() - t:.0f}s"
    except Exception as e:
        msg = " ".join(str(e).split())
        i = msg.find("Out of memory")
        return spec, False, f"{type(e).__name__}: " + (msg[i : i + 300] if i >= 0 else msg[-600:])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="144,180")
    ap.add_argument("--batches", default="1,128,10000,100000")
    ap.add_argument("--lnc", default="1,2")
    ap.add_argument("--add", default="accurate,sloppy")
    ap.add_argument("--split", action="store_true", help="also the split kernel (LNC=2)")
    ap.add_argument("--jobs", type=int, default=4, help="parallel compiles")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="start budget (0: none)")
    a = ap.parse_args()

    def ints(s):
        return [int(v) for v in s.split(",") if v]

    specs = [
        (n, B, lnc, add, "auto")
        for n, B, lnc, add in itertools.product(
            ints(a.sizes), ints(a.batches), ints(a.lnc), a.add.split(",")
        )
    ]
    if a.split:
        specs += [(n, B, 2, "accurate", "split") for n in ints(a.sizes) for B in ints(a.batches)]
    specs.sort(key=lambda s: s[1])  # small batches first: the large ones compile longest

    t0 = time.perf_counter()
    failed, skipped = [], []
    with cf.ProcessPoolExecutor(max_workers=a.jobs) as ex:
        pending = {}
        queue = list(specs)
        while queue or pending:
            while queue and len(pending) < a.jobs:
                if a.max_minutes and time.perf_counter() - t0 > 60 * a.max_minutes:
                    skipped += queue
                    queue = []
                    break
                s = queue.pop(0)
                pending[ex.submit(compile_one, s)] = s
            if not pending:
                break
            done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in done:
                spec, ok, info = f.result()
                del pending[f]
                print(":".join(map(str, spec)), "OK" if ok else "FAIL", info, flush=True)
                if not ok:
                    failed.append(spec)
    print(
        f"\n{len(specs) - len(failed) - len(skipped)} OK, {len(failed)} failed, "
        f"{len(skipped)} skipped, {(time.perf_counter() - t0) / 60:.1f} min"
    )
    if skipped:
        print("skipped: " + " ".join(":".join(map(str, s)) for s in skipped))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
