# PORTING NOTES — AVX floor for the sm_86 fork (Basalt 0.6.2)

Port of the CPU-side "AVX floor" patches from `labastov/basalt-avx` (Basalt 0.8.0) into
`ildargiv/basalt-3060-12gb` (Basalt 0.6.2, sm_86), so the engine runs on a CPU with AVX but
without AVX2/FMA. Branch: `avx-sm86-port`.

## 1. Host

- CPU: Intel Xeon E5-2690 v2 @ 3.00GHz (Ivy Bridge-E, X79 platform), 20 threads.
- `/proc/cpuinfo` flags (relevant): `avx`, `f16c`, `sse4_2` present; **`avx2` and `fma` absent**;
  no `avx512f`. (Note: this CPU does have F16C — the runbook expected it absent; it changes
  nothing: the gate keys on AVX2/FMA, and the AVX-floor files are compiled `-mno-f16c` anyway.)
- GPUs: 2x NVIDIA RTX 3060 12 GB, compute capability 8.6.
- RAM: 64 GB. OS: Ubuntu 24.04 container.
- Toolchain: GCC 13.3.0, CMake 3.28.3, Ninja, CUDA 13.5 (`/usr/local/cuda`), Python 3.12.3.

## 2. What was ported (donor: `git diff v0.8.0...avx/v0.8.0`, three-dot form)

| Layer | Content | Commit |
|---|---|---|
| A | `ggml.h` generic/AVX-floor trait declarations; `cpu.hpp` `Smt` affinity enum; `kq_avx1.cpp` compile guard; `x86_absent.cpp` `quantize_q8_K_avx1` stub | 28ce66361 |
| B | New files: `ggml_cpu_dots_generic.c` (compiled twice: baseline + AVX floor), `q8k_avx1.cpp/.hpp` (Q8_K activation quantizer, 128-bit lanes) — all compile clean against 0.6.2 headers, no adaptation needed | a31f6a041 |
| C | `ggml_cpu_dispatch.cpp` ladder AVX-512 → AVX2 → AVX (`*_generic_avx`) → baseline generic; `native_expert.cpp` `quantize_act()` picks avx512/avx2/avx1/scalar for Q8_K (merged by hand — 0.6.2 include order differs) | d366de400 |
| D | CMake (hand port, no `cmake/*.cmake` files): `_isa_avx1_flags` = `-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c`; `ggml_dots_generic` + `ggml_dots_generic_avx` OBJECT libraries; `q8k_avx1.cpp` added to `kernels_cpu` with per-file AVX1 flags | 0cd537bdc |
| E | Startup gate in `qfn_run.cpp` (`run_engine`): no-AVX → refuse with clear error; AVX-only → run silently; AVX2+ → one-line warning that the original basalt is faster; the old "no AVX-512" warning replaced by an AVX-floor info line | f9e590d74 |
| F | `cpu_warm.cpp`: `warm_logits` split into AVX2 form + portable scalar form + NEON form kept, run-time dispatch on `cpu_avx2_ok()`; `expert_dispatch.cpp`: non-native `act_quant_q8_1` guarded AVX-512/AVX2/error (was an unguarded AVX-512 call) | b3f3ed975 |

### Skipped (with reason)

- `src/platform/cpu.cpp`, `src/kernels/cpu/pool.cpp/.hpp`, `resident_plan.cpp` changes: `--pool-affinity
  smt` thread placement — optional extra, unrelated to the AVX floor.
- `warm_job` 2W-job redesign in `cpu_warm.cpp` (donor): scheduling/perf change of the 0.8.0 era,
  not needed for AVX-only operation.
- Donor's `warm_logits_avx2` kTile=8 tiling: perf-only; the 0.6.2 body was kept and only renamed.
- `cmake/cpu_prefill_libs.cmake`, `cmake/tests_prefill_cpu.cmake`, `cmake/tests_prefill_cpu.cmake`:
  do not exist in this fork; the equivalent lives inline in `CMakeLists.txt` (ported by hand).
- `tests/kernels/cpu/q8k_avx1_test.cpp`: not wired (this fork's test setup for it was not located;
  a standalone parity check was used instead — see §5.2).
- README/Makefile/serve-router/docs/flags-tables: not needed.
- `q2_native_kernels()` (`type == 42 && cpu_kernels_ok()`): intentionally left AVX2/NEON-only —
  on AVX-only CPUs Q2_0 falls back to the ggml dots through the dispatch ladder (verified below).

## 3. Kernel audit (Layer F) — every AVX2+ translation unit

| Kernel TU | Compiled with | Guard at call site | Fallback on AVX-only | Status |
|---|---|---|---|---|
| `expert.cpp` (`q2_0_gguf_rows_multi`, `act_quant_q8_1`) | AVX-512 | `q2_rows_any`/`act_quant_any` behind `cpu_avx512_ok()`; all callers behind `q2_native_kernels()` (AVX2‖NEON) | Q2_0 rows: ggml dispatch generic table; act_quant: non-native path now errors by name | OK (guarded) |
| `q2_avx2.cpp` | AVX2 | `q2_native_kernels()` | Q2_0 via ggml dispatch (generic table has Q2_0) | OK |
| `q2_avx2_vnni.cpp` | AVX-VNNI+BMI2 | `cpu_avxvnni_ok()` inside `q2_avx2.cpp` | base build | OK |
| `iq_avx512.cpp` | AVX-512+BMI2 | `avx512` statics in `native_gu_rows`/`native_down_rows` | `gu_rows_ggml` (dispatch) | OK |
| `iq_avx2.cpp` | AVX2 | `avx2` statics | `gu_rows_ggml` | OK |
| `iq_avx2_vnni.cpp` | AVX-VNNI+BMI2 | `cpu_avxvnni_ok()` inside `iq_avx2.cpp` | base build | OK |
| `iq1_avx2.cpp` | AVX2 | `avx2` statics | `gu_rows_ggml` | OK |
| `nvfp4_avx512.cpp` | AVX-512-VNNI | `cpu_avx512_vnni_ok()` | ggml dispatch | OK |
| `nvfp4_avx2.cpp` | AVX2 | `!avx512_vnni && avx2` | ggml dispatch | OK |
| `nvfp4_avx2_vnni.cpp` | AVX-VNNI-INT8 | `cpu_avxvnni_int8_ok()` inside `nvfp4_avx2.cpp` | base build | OK |
| `nvfp4_avx2_dpbusd.cpp` | AVX-VNNI+BMI2 | `cpu_avxvnni_ok()` inside `nvfp4_avx2.cpp` | base build | OK |
| `mxfp4_avx2.cpp` | AVX2 | `avx2` statics | ggml dispatch | OK |
| `mxfp4_avx2_vnni.cpp` | AVX-VNNI+BMI2 | `cpu_avxvnni_ok()` inside `mxfp4_avx2.cpp` | base build | OK |
| `kq_avx2.cpp` | AVX2 | `kq256_use_type()` requires `avx2`; `bf16_rows_dot_multi` has no callers in-tree | ggml dispatch | OK |
| `exl3_avx2.cpp` / `exl3_avx512.cpp` | AVX2 / AVX-512 | `exl3_isa()` probe | `rows_scalar` reference | OK |
| `ggml_dots_avx2` / `ggml_dots_avx512` | AVX2 / AVX-512 | dispatch ladder | generic rungs | OK |
| `kq_avx1.cpp` | AVX floor | `cpu_avx1_ok()` (router lookahead) | — (it *is* the fallback) | OK |
| `q8k_avx1.cpp` (new) | AVX floor | `quantize_act()` ladder | scalar `from_float` | OK |
| `ggml_cpu_dots_generic.c` x2 (new) | baseline / AVX floor | dispatch ladder last rungs | — (they *are* the fallback) | OK |
| `ggml_quants.c` | none (baseline) | always safe | — | OK |
| `cpu_warm.cpp` `warm_logits` | AVX2 target (was unguarded) | **fixed**: dispatch avx2 → scalar (x86), NEON kept | scalar form | FIXED |
| `expert_dispatch.cpp` non-native act_quant | AVX-512 direct call (was unguarded) | **fixed**: AVX-512 → AVX2 → clear error | error by name (no scalar form exists) | FIXED |

Notes:
- `stq_*` kernels: do not exist in this fork (donor-only) — nothing to guard.
- `inkling2/cpu_experts.cpp` uses `q2_native_kernels()` — guarded the same way; that model is not
  built for qwen4exp anyway.
- MXFP8 (`mx8_gu_rows`/`mx8_down_rows`): call `ggml_mxfp8_q8_0_prep/rows`, which the dispatch ladder
  now makes AVX-aware — safe on AVX-only.
- `quantize_act()` (Q8_K activations, run before every expert call): avx512 → avx2 → **avx1** →
  scalar. On this CPU the avx1 rung runs.
- Q4_K_M path types (Q4_K, Q6_K, Q8_K, Q8_0, IQ* as present in the pack): all have entries in the
  generic traits table, so the dispatch ladder covers them end to end.

## 4. Build

(Built on the target X79 machine itself — its `-march` baseline is the CPU's own; no global
`-march=native` is set anywhere in the CMake files, so no AVX2 leak is possible from host flags.)

Command:
```sh
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp
cmake --build build -j"$(nproc)"
```

Results: **build exit 0**, no errors. Produced `bin/basalt`, `bin/basalt-bench`, `bin/basalt-probe`,
`bin/basalt-vision`. Configured in 4.7 s; full build on 20 threads.

## 5. Verification

### 5.1 Static: no AVX2 instructions in AVX-floor objects — PASS

`objdump -d` over the four AVX-floor objects, counting AVX2-only instruction patterns
(`vfmadd|vfnmadd|vpermd|vpermps|vpbroadcast*|vgather|vcvtph2ps|vcvtps2ph|vpsllv|vpsrlv|ymm*|vinserti128|vextracti128`):

```
== build/CMakeFiles/ggml_dots_generic.dir/.../ggml_cpu_dots_generic.c.o        0
== build/CMakeFiles/kernels_cpu.dir/.../kq_avx1.cpp.o                          0
== build/CMakeFiles/kernels_cpu.dir/.../q8k_avx1.cpp.o                         0
== build/CMakeFiles/ggml_dots_generic_avx.dir/.../ggml_cpu_dots_generic.c.o    0
```

Sanity (flags do work): `kq_avx2.cpp.o` (AVX2 build) counts **10816** hits.

### 5.2 Q8_K AVX1 quantizer parity — PASS

Standalone test (baseline-compiled main, AVX-floor object linked): `quantize_q8_K_avx1` vs
`quantize_row_q8_K_ref` on 64 random blocks (16384 floats):

```
PARITY-OK: avx1 == reference bit-for-bit (64 blocks, 18688 bytes)
```

The test binary ran on this AVX-only CPU without SIGILL, which also proves the AVX-floor
object executes here.

### 5.3 Startup — PASS (gate level)

- `./bin/basalt --help`: exit 0, no illegal instruction, no AVX2 refusal.
- CPU probe test (baseline-compiled, links the real kernels):

```
cpu: Intel(R) Xeon(R) CPU E5-2690 v2 @ 3.00GHz
avx512_ok=0 avx2_ok=0 avx1_ok=1 kernels_ok=0
```

  With these values `run_engine`'s gate takes the `!cpu_kernels_ok()` branch, finds it is not
  Arm64 and `cpu_avx1_ok()` is true → **runs silently**, exactly the Layer E contract.
- `basalt-probe` requires `--model FILE`; not runnable until the pack is downloaded.

### 5.4 Model
(not done per instruction: model pack not downloaded yet — L3/L4 pending)

## 6. Known risks

- The donor was tested only with **Qwen4-35B-A3B-NVFP4** on a Blackwell GPU. Q4_K_M on an
  AVX-only CPU is untested territory; correctness rests on the audit table above, the parity
  test, and the dispatch ladder — first real run is the real test.
- On this CPU the verify warm-up router runs the **scalar** `warm_logits` (no AVX2): correct,
  slower. Expect lower tokens/s than the published AVX2/AVX-512 numbers.
- A **non-native** pack on an AVX-only CPU now stops with a named error (no scalar act_quant
  form exists); native Q4_K_M packs are unaffected.
- This CPU has F16C (the runbook expected it absent); the floor files are compiled `-mno-f16c`
  anyway, so nothing changes — noted for honesty.
- MTP (spec 2) and the two-GPU setup are untested until the model is loaded.