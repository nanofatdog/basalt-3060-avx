# Basalt — AVX-only CPU port for the RTX 3060 (sm_86) fork

Port of the CPU-side **"AVX floor"** patches from `labastov/basalt-avx` (Basalt 0.8.0) into
`ildargiv/basalt-3060-12gb` (Basalt 0.6.2, sm_86), so the engine runs on CPUs that have **AVX
but no AVX2 / FMA** — Intel Sandy Bridge / Ivy Bridge Xeon E5 v1/v2 and Core i7-39xx/49xx (X79).

> สรุปภาษาไทย: แพตช์ nàyทำให้ Basalt รุ่น sm_86 (RTX 3060) รันบน CPU ที่มีแค่ AVX (ไม่มี AVX2/FMA)
> ได้ — ทดสอบบน Xeon E5-2690 v2 + RTX 3060 2 ใบ, บิลด์ผ่าน รันผ่าน และ generate 72 tok/s

## Tested on

- CPU: **Intel Xeon E5-2690 v2** (Ivy Bridge-E) — flags: `avx`, `f16c`, `sse4_2`; **no `avx2`, no `fma`**
- RAM: 62 GB; GPU: **2× NVIDIA RTX 3060 12 GB** (compute 8.6)
- OS: Ubuntu 24.04 (container), GCC 13.3.0, CMake 3.28.3, Ninja, CUDA 13.5 (`/usr/local/cuda`), Python 3.12.3
- Model used for testing: `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-th-wisp35-Ada.basalt` (~29 GiB)

## Branch and commits

Branch **`avx-sm86-port`** based on `origin/main` (`206b1c853`), commits:

| Commit | Content |
|---|---|
| layer A | `ggml.h` generic/AVX-floor trait declarations; `cpu.hpp` `Smt` enum; `kq_avx1.cpp` compile guard; `x86_absent.cpp` `quantize_q8_K_avx1` stub |
| layer B | new files `src/kernels/cpu/ggml/ggml_cpu_dots_generic.c`, `src/kernels/cpu/q8k_avx1.cpp`, `include/basalt/kernels/cpu/q8k_avx1.hpp` |
| layer C | `ggml_cpu_dispatch.cpp` ladder AVX-512 → AVX2 → **AVX** → generic; `native_expert.cpp` `quantize_act()` picks avx512/avx2/**avx1**/scalar for Q8_K |
| layer D | `CMakeLists.txt` (hand port): `_isa_avx1_flags = -msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c`; `ggml_dots_generic` + `ggml_dots_generic_avx` OBJECT libs; `q8k_avx1.cpp` source + per-file flags |
| layer E | startup gate (`qfn_run.cpp`): no AVX → refuse; AVX-only → silent; AVX2+ → warning; old "no AVX-512" warning replaced by AVX-floor info line |
| layer F | `cpu_warm.cpp` `warm_logits` dispatch AVX2/scalar (NEON kept); `expert_dispatch.cpp` non-native `act_quant_q8_1` guarded AVX-512/AVX2/error |
| docs | `PORTING-NOTES.md` (host, ported layers, kernel audit table, build/verification results), `README-AVX-SM86.md`, `data/profiles/qwen4exp-40x256.prof`, `run.sh` |
| vision | `src/models/qwen4exp/serve/qfn_engine.hpp`: `kVisMaxImages` 32 → **4096** (the upstream 0.8.0 value) — more than 32 pictures per conversation (tested: 33 images in one request) |

Full kernel audit (every AVX2+ translation unit, its guard and fallback) is in **`PORTING-NOTES.md`**.

## Backup contents (this package)

- `basalt-avx-sm86-port.bundle` — complete git bundle (branch `avx-sm86-port`, self-contained)
- `patches/` — one `git format-patch` file per commit (apply with `git am`)
- `avx-sm86-port.diff` — full diff `origin/main..avx-sm86-port`
- `README.md` (this file), `PORTING-NOTES.md`, `run.sh`, `qwen4exp-40x256.prof`

## Install next time

1. Get the source:
   ```sh
   # from the bundle (self-contained):
   git clone -b avx-sm86-port /path/to/basalt-avx-sm86-port.bundle basalt-3060-12gb
   # or from upstream base + patches:
   git clone https://github.com/ildargiv/basalt-3060-12gb.git basalt-3060-12gb
   cd basalt-3060-12gb && git checkout -b avx-sm86-port origin/main
   git am /path/to/patches/*.patch
   ```
2. Toolchain: CUDA 13.x with `nvcc` (tested 13.5), GCC 13+, CMake 3.24+, Ninja, Python 3.12 with `python3-venv`.
3. Configure and build:
   ```sh
   export PATH=/usr/local/cuda/bin:$PATH
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp
   cmake --build build -j"$(nproc)"
   # -> bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
   ```
4. Python server env:
   ```sh
   python3 -m venv .venv        # needs the python3.12-venv package
   .venv/bin/pip install -r requirements.txt
   ```
5. Expert profile: `data/profiles/qwen4exp-40x256.prof` is **included in the branch**
   (it is the fork's shipped `qwen4exp-41x256.prof`, whose header is 40 layers × 256 experts).
   Without it the IQ3_XXS pack fails with `verify: needs the profile-filled VRAM expert tier`;
   in `--gpu-mode peer` it fails with `a peer card needs an expert profile and the expert cache`.
6. Make the run-time folders:
   ```sh
   mkdir -p /root/basalt-profiles /root/basalt-3060-12gb/basalt-conversations
   ```
7. Put the model pack somewhere (it is **not** in this repo; `*.basalt` is git-ignored) and set
   its path in `run.sh` (`MODEL=...` or edit the serve line).
8. Run and test:
   ```sh
   bash run.sh
   curl -s http://127.0.0.1:8080/v1/models -H 'Authorization: Bearer 1234'
   ```

## Working run command (tested)

```sh
./bin/basalt serve \
  /root/models/IQ3_XXS/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-th-wisp35-Ada.basalt \
  --kv int8 \
  --max-context 524288 \
  --max-running 4 \
  --gpu 0,1 --gpu-mode peer \
  --ple-io ram \
  --ram-reserve-mib 8192 \
  --expert-profile-save /root/basalt-profiles/qwen4.prof \
  --prompt-cache 16 \
  --conversation-cache-mib 16384 \
  --conversation-cache-slots 16 \
  --conversation-cache-disk-mib 32768 \
  --conversation-cache-min-tokens 0 \
  --conversation-cache-dir /root/basalt-3060-12gb/basalt-conversations/ \
  --thinking-loop-tokens 128 \
  --reasoning-budget-tokens 8192 \
  --vision dynamic \
  --spec 0 \
  --host 0.0.0.0 --port 8080 \
  --api-key 1234
```

Notes:
- `--max-context 524288` works because the KV cache is elastic (`kv 0.3/23.8GiB cuda0 elastic
  slots=4` in the start log — cells are backed only as conversations grow).
- `--spec 0` is required: MTP (`--spec > 0`) fails with this pack (see Known issues).
- `--max-running 4` gives 4 concurrent agent slots; for fast agent switching give each agent a
  session header the server understands (`x-session-id`, `x-claude-code-session-id`,
  `x-session-affinity`, ...) so it continues the K/V of its own slot.

## Test results (recorded)

- Build: exit 0, no errors. `PORTING-NOTES.md` has the commands.
- AVX-floor objects contain **0** AVX2 instructions (`q8k_avx1.cpp.o`, `kq_avx1.cpp.o`,
  `ggml_cpu_dots_generic*.o`); sanity check: `kq_avx2.cpp.o` has 10,816 AVX2 hits.
- `quantize_q8_K_avx1` == scalar reference **bit-for-bit** (64 blocks).
- CPU probe: `avx512_ok=0 avx2_ok=0 avx1_ok=1 kernels_ok=0` → gate runs silently (AVX-only target).
- Generation (spec 0, ctx 16384): 1 GPU 42.7 t/s; 2 GPU peer 71.8 t/s (34 tokens).
- 4 concurrent short requests: ~100–111 t/s aggregate (each ~25–30 t/s).
- GPU util during decode: main GPU ~57–65 %, peer GPU ~5 % (peer holds experts and serves them
  over PCIe, `pcie=10–29 %`; it does not compute during decode).
- Picture limit: `kVisMaxImages` raised 32 → 4096; a request with **33 images** and one text part
  was accepted (prompt 399 tokens, generation ok).
- Old conversation-cache files (`basalt-conversations/*.bcs`) written by the 32-limit build carry
  the old running-state head size; if restoring them complains, clear that folder once.

## Known issues / notes

- **MTP (`--spec > 0`) does not work with this pack on this fork**:
  - 2 GPU peer: `mtp: the draft head's argmax scratch does not fit`
  - 1 GPU: `q80_mmvq_rows: unsupported shape (n_in 2048, n_out 106568)`
  Use `--spec 0`. There is no `--drafter` flag in 0.6.2 (MTP is auto-detected from the pack).
- The "Ada" IQ3_XXS pack produces fallback warnings on sm_86 (expected, works):
  `mid_chain: device not covered ... the unfused kernels run`, `the device-planned MoE tail is
  off: an expert format the kernels do not cover`, `fallback: dense_tc projection on native_mmvq`.
- Video input off (`no FFmpeg libraries found`); images work (`--vision dynamic`, `images=on`).
- Flags that do **not** exist in this fork: `--conversation-cache-disk-queue-mib`,
  `--conversation-cache-disk-min-tokens`, `--thinking-max-codeblocks`, `--drafter`.
  Use `--conversation-cache-min-tokens` instead; `--vision` takes a mode (`off|dynamic|cpu|GPU#`).
- No model files are committed: `.gitignore` ignores `*.basalt` / `*.gguf` / `/models/`.

## Push to GitHub

```sh
git remote add myfork https://github.com/<you>/<repo>.git
git push myfork avx-sm86-port
```

Be sure to include the original license/attribution: the AVX-floor patches come from
`labastov/basalt-avx`; the base fork is `ildargiv/basalt-3060-12gb`; original engine
`jesdga95/basalt`.
