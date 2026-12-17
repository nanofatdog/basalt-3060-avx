# Basalt 3060 AVX — RTX 3060 (sm_86) on an AVX-only CPU

![Basalt server dashboard on 2× RTX 3060 with an AVX-only Xeon — MTP --spec 8 at 151.7 tok/s](docs/assets/basalt-avx-dashboard.png)

*The stats page on this setup after the MTP fix: decode 151.7 tok/s, 162,151-token prompt read in 1.11 s (100 % cached), VRAM 87 % / peer 12.7 %.*

Basalt **0.6.2** (`ildargiv/basalt-3060-12gb`, RTX 3060 / sm_86) ported to run on CPUs that have
**AVX but no AVX2 / FMA** — Intel Sandy Bridge / Ivy Bridge Xeon E5 v1/v2, Core i7-39xx/49xx
(X79 platform). The engine executes the CPU expert kernels on the AVX floor and keeps the GPU
path intact, so Qwen4-35B-A3B ran on **2× RTX 3060 12 GB + Xeon E5-2690 v2** even though the CPU
is from 2013 and has no AVX2.

> **สรุปภาษาไทย:** โปรเจกต์นี้คือ Basalt รุ่น sm_86 (RTX 3060) ที่พอร์ต patch "AVX floor" จาก
> `labastov/basalt-avx` (Basalt 0.8.0) มาลง Basalt **0.6.2** ทำให้รันบน CPU ที่มีแค่ AVX
> (ไม่มี AVX2/FMA) ได้ — ทดสอบจริงบน **Xeon E5-2690 v2 + RTX 3060 2 ใบ** บิลด์ผ่าน รันผ่าน
> generate ได้ 72 tok/s (1 GPU 42.7 tok/s) และเมื่อเปิด **MTP `--spec 8`** (แก้แล้ว รองรับ head
> n_embd 2048) วัดได้ **151.7 tok/s** (ดูรูปด้านบน), ทดสอบส่ง 33 รูปใน request เดียวได้,
> context 512K ใช้ได้ และ KV pool รับบทสนทนาเต็ม 512K ได้ 1 บทสนทนาพร้อมกัน
>
> ใช้กับโมเดล `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-th-wisp35-Ada.basalt` (~29 GiB,
> ไม่ได้อยู่ใน repo) — ดูวิธีรันในหัวข้อ [Run](#run)

## สารบัญ

- [Hardware tested](#hardware-tested)
- [What was changed](#what-was-changed)
- [Build](#build)
- [Run](#run)
- [Performance measured](#performance-measured)
- [Known issues / limits](#known-issues--limits)
- [Backup](#backup)
- [Credits & license](#credits--license)

## Hardware tested

| | |
|---|---|
| CPU | **Intel Xeon E5-2690 v2** (Ivy Bridge-E) — `avx`, `f16c`, `sse4_2`; **no `avx2`, no `fma`** |
| RAM | 62 GB |
| GPU | **2× NVIDIA RTX 3060 12 GB** (compute 8.6), peer mode |
| OS / toolchain | Ubuntu 24.04, GCC 13.3.0, CMake 3.28.3, Ninja, CUDA 13.5 (`/usr/local/cuda`), Python 3.12.3 |
| Model tested | `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-th-wisp35-Ada.basalt` (~29 GiB) |

> The pack is **not** in this repo (`*.basalt` / `*.gguf` are git-ignored). Its license is the
> model's own — get it from its publisher.

## What was changed

Branch **`avx-sm86-port`** on top of `origin/main` (`206b1c853`). Full details, the kernel audit
table and verification output are in [`PORTING-NOTES.md`](PORTING-NOTES.md).

| Commit | Content |
|---|---|
| layer A | `include/basalt/ggml/ggml.h` generic / AVX-floor trait declarations; `cpu.hpp` `Smt` enum; `kq_avx1.cpp` compile guard; `x86_absent.cpp` `quantize_q8_K_avx1` stub |
| layer B | new files: `src/kernels/cpu/ggml/ggml_cpu_dots_generic.c` (compiled twice: baseline + AVX floor), `src/kernels/cpu/q8k_avx1.cpp`, `include/basalt/kernels/cpu/q8k_avx1.hpp` |
| layer C | `ggml_cpu_dispatch.cpp` ladder **AVX-512 → AVX2 → AVX → generic**; `native_expert.cpp` `quantize_act()` picks avx512 / avx2 / **avx1** / scalar for Q8_K |
| layer D | `CMakeLists.txt` hand port: `_isa_avx1_flags = -msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c`; `ggml_dots_generic` + `ggml_dots_generic_avx` OBJECT libs; `q8k_avx1.cpp` source + per-file flags |
| layer E | startup gate `qfn_run.cpp`: **no AVX → refuse; AVX-only → silent; AVX2+ → warning** that the original fork is faster; old "no AVX-512" warning replaced by an AVX-floor info line |
| layer F | `cpu_warm.cpp` `warm_logits` dispatch AVX2 / scalar (NEON kept); `expert_dispatch.cpp` non-native `act_quant_q8_1` guarded AVX-512 / AVX2 / clear error |
| vision | `src/models/qwen4exp/serve/qfn_engine.hpp`: `kVisMaxImages` **32 → 4096** (upstream 0.8.0 value) — tested with **33 images in one request** |
| profile | `data/profiles/qwen4exp-40x256.prof` (the fork's shipped `qwen4exp-41x256.prof`, header is 40 layers × 256 experts) — required or `verify` refuses the pack |
| MTP fix | `src/models/qwen4exp/kernels/q80_proxy.cu`: generic plain-Q8_0 row-mapped kernel for `q80_mmvq_rows` (n_embd 2048); `src/models/qwen4exp/decode/mtp/head.cpp`: build the Q8_0 draft proxy only when the head is in bit planes — fixes `q80_mmvq_rows: unsupported shape (n_in 2048, n_out 106568)` and `mtp: the draft head's argmax scratch does not fit` |
| MTP enable | `run.sh` + this README: `--spec 8` (was `--spec 0`), MTP results and fix notes |
| extra | `run.sh` (tested 512K config), this README, `docs/assets/basalt-avx-dashboard.png`, `.gitignore` |

The AVX-floor objects contain **0** AVX2 instructions (verified with `objdump`); `q8k_avx1` matches
the scalar reference **bit-for-bit** (64 blocks); CPU probe gives
`avx512_ok=0 avx2_ok=0 avx1_ok=1 kernels_ok=0` → the startup gate runs silently.

## Build

Requirements: CUDA 13.x with `nvcc` (tested 13.5), GCC 13+, CMake 3.24+, Ninja, Python 3.12 with
`python3-venv`.

```sh
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp
cmake --build build -j"$(nproc)"
# -> bin/basalt  bin/basalt-bench  bin/basalt-probe  bin/basalt-vision
```

Python server environment (needed for `basalt serve`):

```sh
python3 -m venv .venv          # needs the python3.12-venv package
.venv/bin/pip install -r requirements.txt
```

`-DCMAKE_CUDA_ARCHITECTURES=86` is the whole point: upstream defaults to 120 (Blackwell).

## Run

1. Put the model pack somewhere, e.g. `/root/models/IQ3_XXS/…-Ada.basalt`, and set its path in
   `run.sh` (or edit the `serve` line below).
2. Create the runtime folders:
   ```sh
   mkdir -p /root/basalt-profiles /root/basalt-3060-12gb/basalt-conversations
   ```
3. Start:

```sh
./bin/basalt serve \
  /root/models/IQ3_XXS/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-th-wisp35-Ada.basalt \
  --kv int8 \
  --max-context 524288 \
  --max-running 2 \
  --gpu 0,1 --gpu-mode peer \
  --ple-io ram \
  --ram-reserve-mib 16384 \
  --expert-profile-save /root/basalt-profiles/qwen4.prof \
  --prompt-cache 16 \
  --conversation-cache-mib 16384 \
  --conversation-cache-slots 24 \
  --conversation-cache-disk-mib 32768 \
  --conversation-cache-min-tokens 0 \
  --conversation-cache-dir /root/basalt-3060-12gb/basalt-conversations/ \
  --thinking-loop-tokens 64 \
  --reasoning-budget-tokens 16384 \
  --vision dynamic \
  --spec 8 \
  --host 0.0.0.0 --port 8080 \
  --api-key 1234
```

or simply `bash run.sh`.

Why these flags:

- `--max-context 524288` — works because the KV cache is **elastic** (cells are backed as the
  conversation grows: `kv 0.3/23.8GiB cuda0 elastic slots=2`). One full 512K conversation fits.
- `--max-running 2` — slots backed by the KV pool; `--parallel` is refused for this model.
- `--gpu 0,1 --gpu-mode peer` — the second RTX 3060 holds an expert tier; peer mode needs the
  expert profile (below).
- `--spec 8` — MTP speculative decoding (the pack's draft head, ~60 % draft acceptance).
  `--drafter` is not a flag in 0.6.2: MTP is auto-detected from the pack and enabled by `--spec`.
- `--expert-profile-save` — writes what the adaptive tier learned; at start the shipped
  `data/profiles/qwen4exp-40x256.prof` is placed.
- Conversation cache (`--conversation-cache-*`) parks idle conversations in RAM/disk so switching
  agent sessions is fast. `--conversation-cache-min-tokens 0` parks even short ones.
- `--vision dynamic` — images on (video needs FFmpeg libs, see Known issues).
- `--api-key` is open/auth key for the OpenAI/Anthropic endpoints — change it.

Test:

```sh
curl -s http://127.0.0.1:8080/v1/models -H 'Authorization: Bearer 1234'
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'Authorization: Bearer 1234' \
  -d '{"model":"Swift Qwen4-35B-A3B GSQ-RCO IQ3_XXS abliterated TH-wisp35",
       "messages":[{"role":"user","content":"Say hello in one sentence."}],
       "max_tokens":32}'
```

Stats page: `http://127.0.0.1:8080/` (the screenshot at the top is this page).

## Performance measured

On Xeon E5-2690 v2 + 2× RTX 3060, pack IQ3_XXS:

| Setup | Prompt | Generation |
|---|---|---|
| 1 GPU, ctx 16384, `--spec 0` | 27.8 tok/s | **42.7 tok/s** |
| 2 GPU peer, ctx 16384, `--spec 0` | 60.4 tok/s | **71.8 tok/s** |
| 2 concurrent requests, `--spec 0` | — | ~89–93 tok/s total |
| 4 concurrent requests, `--spec 0` | — | ~100–111 tok/s total |
| 2 GPU peer, MTP `--spec 8` (33-token prompt) | 107.9 tok/s | **82.4 tok/s** (draft accepted 12/20 = 60 %) |
| 1 GPU, MTP `--spec 8` (33-token prompt) | 60.9 tok/s | **60.3 tok/s** (draft accepted 11/18 = 61 %) |
| 2 GPU peer, MTP `--spec 8` (dashboard run; 162,151-token prompt, 100 % cached) | — | **151.7 tok/s** |

- GPU util during decode: main card ~57–65 %, peer card ~5 % (peer holds experts and serves them
  over PCIe, `pcie=10–29 %`; it does not compute during decode).
- 512K context: KV pool fits about **718 336 cells** in 2 slots (1 048 576 at full context);
  a full 512K conversation needs 524 288 cells → **one full 512K conversation at a time**.
- A ~396 845-token prompt took ~280 s to prefill (1 402.7 tok/s); its conversation backed
  397 104 cells (~4.5 GiB).

These numbers come from the actual run logs; `PORTING-NOTES.md` has the build/verification output.

## Known issues / limits

- **MTP (`--spec > 0`) now works with this pack** (fixed in the sm_86 port): the Q8_0 head's
  bit-plane q80p layout only supports n_embd 2560, so this 2048-wide head stays plain Q8_0 and
  the MTP path hit `q80_mmvq_rows: unsupported shape (n_in 2048, n_out 106568)`; the draft-head
  proxy was also built from the wrong layout (0 % draft acceptance) and its VRAM use made the
  peer mode fail with `mtp: the draft head's argmax scratch does not fit`. The port adds a
  generic plain-Q8_0 row-mapped kernel (`q80_proxy.cu`) and gates the Q8_0 proxy on
  `head_->planes()` (`mtp/head.cpp`).
- **KV pool limit.** The pool is ~718k cells for 2 slots (not 2×512K). Two ~400k-token
  conversations at once → `the KV pool has no room for this prompt (the KV pool has no room and
  no running slot to preempt)`. Keep one big conversation at a time, reuse the same session
  (`x-session-id` header) so the KV is reused, or use `--kv q4_0` / a smaller `--max-context`.
- **Picture limit raised to 4096** per conversation (upstream 0.8.0 value; 0.6.2 had 32).
  Old conversation-cache `.bcs` files from the 32-limit build may log
  `K/V shorter than the match; the file is dropped` — clear `basalt-conversations/` once.
- The "Ada" IQ3_XXS pack prints fallback warnings on sm_86 (works fine):
  `mid_chain: device not covered (28 SMs ... need 16 ...): the unfused kernels run`,
  `the device-planned MoE tail is off: an expert format the kernels do not cover`,
  `fallback: dense_tc projection on native_mmvq`.
- Video input is off (`no FFmpeg libraries found`); images work.
- Flags that **do not exist** in this 0.6.2 fork: `--conversation-cache-disk-queue-mib`,
  `--conversation-cache-disk-min-tokens`, `--thinking-max-codeblocks`, `--drafter`.
  Use `--conversation-cache-min-tokens`; `--vision` takes a mode (`off|dynamic|cpu|GPU#`).
- On a CPU **with AVX2/FMA** the original `ildargiv/basalt-3060-12gb` fork is faster — the startup
  gate warns about it. This port targets AVX-only CPUs.
- The donor (`labastov/basalt-avx`) was tested only with Qwen4-35B-A3B-NVFP4 on a Blackwell GPU;
  IQ3_XXS on AVX-only is new territory — tested here for the first time.

## Backup

A self-contained backup of the port lives on the build host:

- `/root/basalt-avx-sm86-backup/`
  - `basalt-avx-sm86-port.bundle` — full git bundle (`git clone -b avx-sm86-port …`)
  - `patches/` — one `git format-patch` file per commit (`git am patches/*.patch`)
  - `avx-sm86-port.diff`, `README.md`, `PORTING-NOTES.md`, `run.sh`, `qwen4exp-40x256.prof`

Reinstall from the bundle:

```sh
git clone -b avx-sm86-port /path/to/basalt-avx-sm86-port.bundle basalt-3060-12gb
```

## Credits & license

- Original engine: [`jesdga95/basalt`](https://github.com/jesdga95/basalt)
- sm_86 / RTX 3060 fork: [`ildargiv/basalt-3060-12gb`](https://github.com/ildargiv/basalt-3060-12gb) (Basalt 0.6.2)
- AVX-floor donor: [`labastov/basalt-avx`](https://github.com/labastov/basalt-avx) (Basalt 0.8.0)
- ggml / llama.cpp dot products (MIT) — see `THIRD_PARTY_LICENSES`
- This branch's changes: **MIT** (same as the project, `LICENSE`, © 2026 Jesús Gulfo)
- This repository: <https://github.com/nanofatdog/basalt-3060-avx> (public)
