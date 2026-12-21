# Mistral 5 Nano (95B) on a 24 GB RTX 5090M — v4

A practical, reproducible setup for running **Mistral 5 Nano Preview** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) at full native **MXFP4** quality on a single **24 GB RTX 5090 Laptop GPU + 96 GB DDR5** (tested on an Olares One — works on any 24 GB Blackwell laptop or mini-PC).

- **Live Recipe & Benchmarks:** https://batschu.com/recipes/mistral-5-nano-95b-a7b-rtx5090m/
- **Model:** 95.2B total / 6.7B active MoE · Native MXFP4 weights (zero extra quantization loss) · Vision · 1M context
- **Engine (v4):** [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `main` (`8d78deb50`, **+218 upstream commits over v3**) + **7 open upstream PRs** (incl. **#3827** SM120 single-GPU sparse `W_down` / TMA prefill / Tensor-Core SDSA, **#3508 `mx_vhead`**, **#3841/#3842** VMM reclaim) + **our own AVX2 sparse MXFP4 `W_down` kernel** + **our 24 GB RTX 5090M & Solo32 optimizations** ([`patches/`](patches/))

---

## What's New in v4 (Dec 21, 2026)

Three big breakthroughs stack cleanly on top of **Basalt `v0.10.0+` (`8d78deb50`)** — all **100% lossless native MXFP4**:

1. **Upstream `main` (+218 commits) + PR `#3827` (SM120 Single-GPU Fusion Stack):** Brings upstream's 32-row greedy verifier (`#3678`), native spare-KV expert lending & reclaim (`#3308`, `#3505`, `#3584`, `#3748`), persistent TMA MXFP8 prefill (`mx8_dense`, **1.30–1.52×** faster on `sm_120`), SM120 Tensor-Core SDSA panels, 32-row decode fusions, plus chunked VMM tail reclaim (`#3841`), CUDA graph pool eviction (`#3842`), fused prompt router (`#3806`), contiguous MXFP4 staging (`#3239`), `--kv-pool` floors (`#3213`), and our proven 2-stage verify head (`#3508 mx_vhead`).
2. **Our New AVX2 Sparse MXFP4 `W_down` Kernel ([`02-batschu-avx2-sparse-wdown.patch`](patches/02-batschu-avx2-sparse-wdown.patch)):** Stock PR `#3827` gated `init_sparse_down()` behind `cpu_avx512_ok()`, which disabled **both CPU and GPU** sparse `W_down` on Intel Core Ultra 9 275HX (Arrow Lake), Raptor Lake, Alder Lake, and AMD Zen 3 (all AVX2, no AVX-512!). We implemented `mxfp4_256_sparse_down_rows` in AVX2 (`batch bit_diff=0`, processing 64 rows as two 32-row halves with zero YMM register spills), unlocking unified column-major sparse `W_down` across 29×512 experts (permuted in `1.12 s` at load). Controlled A/B shows **our AVX2 kernel alone adds +19.9 tok/s (`+11.9%`) on `conv`, +36.7 tok/s (`+13.2%`) on `struct`, and +10.9 tok/s (`+6.4%`) on `prose`**.
3. **Solo32 Greedy Lookup Unlocked on `--max-running 8` (`BASALT_M5_SOLO_VERIFY32=1`):** Upstream restricted 32-row greedy suffix verification to `--max-running 1` (`m_.slots() == 1`). Because `basalt serve` already routes lone active rounds (`group.size() == 1`) through the solo `decode_window()` path while capping multi-slot `decode_batch()` (`c >= 2`) to `<= 4–5` rows/slot, gating `max_lookup_window()` on `w_.R == kSoloRows` safely unlocks full 32-row greedy lookup for single-user bursts **without touching multi-slot batching** — jumping `basalt-bench tg conv` to **211.5 tok/s** and `tg struct` to **811.3 tok/s (`97.6%` accept, `17.15` avg draft length)** while keeping `c=4` (**365.9 tok/s**) and `c=8` (**490.4 tok/s**) rock-solid.

| Metric (100% Lossless · Native MXFP4 · INT8 KV) | v1 (`72a72749`) | v2 (`e2c1fa7a`) | v3 (`4b20ddcfc`) | **v4 (`8d78deb50` + `#3827` + AVX2 Sparse + Solo32)** | Delta (v4 vs v3) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **16K Prompt Prefill** (`basalt-bench pp16384`) | 6,356 tok/s | 6,473 tok/s | 6,799 tok/s | **8,145–8,332 tok/s** | **+19.8% to +22.5%** |
| **64K Prompt Prefill** (`basalt-bench pp65536`) | — | — | 7,028 tok/s | **8,164 tok/s** | **+16.2%** |
| **Chat Decode** (`basalt-bench tg conv`) | 152 tok/s | 159.8 tok/s | 170.2 tok/s | **211.5 tok/s** | **+24.3%** |
| **Structured / Code Decode** (`basalt-bench tg struct`) | 246 tok/s | 246.7 tok/s | 263.9 tok/s | **811.3 tok/s** *(313.9 w/o Solo32)* | **+207.4% (3.07×)** |
| **Prose Decode** (`basalt-bench tg prose`) | 145 tok/s | 152.3 tok/s | 159.9 tok/s | **185.5 tok/s** | **+16.0%** |
| **Live OpenAI API Mean (`t=0.0`, 3 prompts)** | — | 161.7 tok/s | 169.7 tok/s | **201.4 tok/s** | **+18.7%** |
| **Live Python Coding (`t=0.0`, decode)** | — | — | 172.4 tok/s | **221.6 tok/s** | **+28.5%** |
| **Live German Technical Prose (`t=0.0`, decode)** | 132–145 tok/s | 149.9 tok/s | 167.9 tok/s | **187.0 tok/s** | **+11.4%** |
| **Live Structured JSON (`t=0.0`, decode)** | — | 152.3 tok/s | 168.8 tok/s | **195.6 tok/s** | **+15.9%** |
| **Cold Request TTFT** (Python, `t=0.0`) | 433.5 ms | 277.6 ms | 271.4 ms | **234.3 ms** | **−13.7%** *(−46% vs v1)* |
| **Live OpenAI API Mean (`t=1.0`, 3 prompts)** | — | 143.0 tok/s | 146.0 tok/s | **173.5 tok/s** | **+18.8%** |
| **4 Parallel Users (`c=4`, aggregate)** | — | — | 300.0 tok/s | **365.9 tok/s** *(91.5 / stream)* | **+22.0%** |
| **8 Parallel Users (`c=8`, aggregate)** | — | — | 410.7 tok/s | **490.4 tok/s** *(61.3 / stream)* | **+19.4%** |

*(Full 3-arm A/B control proving the exact contribution of our AVX2 sparse `W_down` kernel + Solo32 A/B + all 10 parity suites are in [`results/v4_bench_ab.txt`](results/v4_bench_ab.txt) and [`results/v4_live_bench.json`](results/v4_live_bench.json). Full v2 long-context 64K–1M haystack benchmarks remain in [`results/`](results/).)*

---

## Which Engine Is Fastest? (Cross-Engine Sweep)

Benchmarked on the **Olares One** (RTX 5090M 24 GB @ 175 W, Core Ultra 9 275HX, 96 GB DDR5-5600) against competing GitHub engines/forks released for Mistral 5 Nano:

| Engine | Context | Chat / Prose | Structured / Code | 16K–64K Prompt Read | Notes |
| --- | :---: | ---: | ---: | ---: | --- |
| **Basalt v4 (v0.10.0+ · Our 24 GB Build)** | **1M** | **186–222 tok/s** | **314–811 tok/s** | **8,145–8,332 tok/s** | **Winner** — lossless MXFP4, `#3827` TMA/SDSA + AVX2 Sparse `W_down` + `mx_vhead` + Solo32 |
| Basalt v3 (`4b20ddcfc` + `mx_vhead`) | 1M | 160–170 tok/s | 264 tok/s | 6,799–7,028 tok/s | Previous release (archived in `patches/`) |
| Basalt v2 (`e2c1fa7a` + 12 PRs) | 1M | 152–160 tok/s | 247–250 tok/s | 6,473–6,926 tok/s | Archived in `patches/` |
| Basalt v0.9.0 Stock (`community-1`, PR `#3340`) | 59K | 143–153 tok/s | 229–234 tok/s | 6,667–6,685 tok/s | Identical Olares One; starves MTP drafter & no Elastic 1M |
| Basalt v0.9.0 Stock (`--max-context 1M`) | 1M | 131–132 tok/s | 228 tok/s | 6,661 tok/s | Locks 6.5 GB VRAM upfront (−15% chat speed) |
| **NInfer-all** (`2026-12-18/19`, MTP) | 64K | 109 tok/s | 109 tok/s | 3,634 tok/s | 4.6 GB fixed workspace limits 24 GB expert cache |
| **`llama.cpp`** (PR `#35028`, P-cores) | 32K | 32 tok/s | 32 tok/s | 452 tok/s *(8K)* | Static layer offload (only 4 MoE layers fit) |

*(Other 24 GB community engines — `V3sr/chonk.cpp` ~112–134 tok/s on 4090, `Brontir/NInferno` 44–64 tok/s on 4090, `RubenTorney/Strata` ~132 tok/s, `mw00/project-maya` 84–97 tok/s on 24 GB — remain far behind patched Basalt on Blackwell.)*

---

## What We Built & Tuned for 24 GB GPUs

Our v4 patch set ([`patches/`](patches/)) layers cleanly onto Basalt **`8d78deb50` (`v0.10.0+`)** (verified **0-line diff / bit-identical git tree** via `git apply`):

1. **AVX2 sparse MXFP4 `W_down` kernel ([`patches/02-batschu-avx2-sparse-wdown.patch`](patches/02-batschu-avx2-sparse-wdown.patch))** — implements `mxfp4_256_sparse_down_rows` so non-AVX-512 CPUs (Intel Core Ultra / Arrow Lake, Raptor Lake, Alder Lake, AMD Zen 3) run the exact same column-major sparse `W_down` fast path on both CPU and GPU as AVX-512 hosts (`BASALT_M5_NO_SPARSE_DOWN=1` disables if ever needed for A/B testing).
2. **Solo32 greedy suffix verification with `--max-running 8` (`BASALT_M5_SOLO_VERIFY32=1`)** — allocates `verify_rows=32` (`kSoloRows`) for solo windows and enables `max_lookup_window()` when `w_.R == kSoloRows`, boosting solo structured/code decode up to **811.3 tok/s** and chat to **211.5 tok/s** while keeping multi-slot batching (`c=4` / `c=8`) 100% isolated on the standard `kRows=16` batch path.
3. **Two-stage MXFP8 verify head (`#3508 mx_vhead`) integrated with Elastic 1M KV** — screens Mistral 5 Nano's 262,144-row LM head with a 240 MiB 2-bit int8 tensor-core proxy and exact 0-ULP rescoring (now works up to 64 columns, covering full 32-row Solo32 windows too!). Wired to `sz.need - sz.lendable` so it stays active with `--max-context 1048576` (`BASALT_M5_NO_VHEAD=1` toggles off).
4. **Elastic 1M context (`BASALT_M5_STARTUP_KV_CAP=32768`) + Chunked VMM Reclaim (`#3841` / `#3842`)** — opens **6,340 MiB** of spare startup KV for GPU experts at load, expands elastically up to 1M via VMM lend when long prompts arrive, and immediately reclaims tail VRAM (`2.88 GiB` reclaimed in <1 s after `c=8` bursts) without restarts.
5. **Pin all `512 / 512` MTP drafter experts on GPU (`BASALT_M5_MTP_WEIGHT=3.15`) + Calibrated Start Profile (`configs/mistral5-calibrated.profile`) + Fast Adaptation (`ADMIT_USES=1`, `HALF_LIFE=128`, `ADMIT_MARGIN=1`, `PROMPT_PASS=3`)** — cuts cold Python TTFT to **234.3 ms**.
6. **CPU `performance` governor + `--pool-workers 21`** — sustains ~89–90% of dual-channel DDR5-5600 peak bandwidth across all cores.
7. **Optional `--before-load CMD` hook** — exposes Basalt's internal `before_load` server hook on the CLI for multi-workload GPU nodes.

### Optional v2 Experiments (Archived in `patches/`, OFF by Default)

- **`--kv-resident N` (PR `#3303`, lossless):** Archived in `patches/03-upstream-pr-3303-kv-resident.patch` (for v2 base).
- **`--route-tail-skip R` (ported from `KurrynDev13/Basalt-Ada#81`, LOSSY):** Archived in `patches/04-opt-in-route-tail-skip.patch` (for v2 base). **v4 lossless (`212 / 811 / 186 tok/s`) blows past v2 lossy routing with zero quality compromise.**

---

## Real-World Performance & Quality (v4 Lossless Default)

All live tests ran against the production OpenAI API (`:8080`, 1M context, `--kv int8`, `--vision dynamic`, `--max-running 8`, `--expert-profile mistral5-calibrated.profile`):

### Speed

| Workload | Speed (v4 Lossless) | Power / Temp |
| --- | ---: | --- |
| `basalt-bench` (`conv` / `prose` / `struct` / `pp16384`) | **211.5 / 185.5 / 811.3 / 8,145 tok/s** | 175 W limit |
| `basalt-bench` (`pp65536`, 64K prompt read) | **8,164 tok/s** *(7,810 wall)* | 175 W limit |
| Live Python coding (`t=0.0` / `t=1.0`, cold TTFT **234.3 ms**) | **221.6 / 189.3 tok/s** | 153–172 W · 60–65 °C |
| Live German technical prose (`t=0.0` / `t=1.0`) | **187.0 / 161.4 tok/s** | 142–152 W · 61–66 °C |
| Live Structured JSON (`t=0.0` / `t=1.0`) | **195.6 / 169.8 tok/s** | 141–148 W · 64–65 °C |
| 4 parallel users (`c=4`) | **365.9 tok/s** *(91.5 / stream)* | 146 W · 68 °C |
| 8 parallel users (`c=8`) | **490.4 tok/s** *(61.3 / stream)* | 147 W · 68 °C |
| 64K / 256K / 512K document needle recall *(v2 baseline)* | **156.3 / 178.4 / 162.7 tok/s** | **PASS** *(6,747 / 5,714 / 4,362 pp)* |
| ~1M document (933K tokens) *(v2 baseline)* | **2,840 tok/s** read · **118.7 tok/s** decode | 22.8 GB VRAM · 57.0 GB RAM |

### Quality & CUDA Parity Verification

- **Zero extra quantization loss:** Native MXFP4 + `--kv int8` (KLD `0.0048`, `97.48%` BF16 top-1 agreement).
- **All 10 v4 CPU & CUDA parity suites (`sm_120`, Release) 100% PASS:**
  - `mxfp4_cpu_rows_test`: **PASS** (`permute_down_colmajor` byte-exact; our AVX2 `sparse_down` 768×4096 @ 82% zero: `vs f64 abs=1.791e-04`, **`batch bit_diff=0`**)
  - `mx8_dense_test`: **OK** (`0` diffs; persistent TMA 1.30–1.52× speedup)
  - `native_expert_parity --gateless --down-sparse`: **OK**
  - `mmvq_mx_parity`: **OK** · `moe_mxfp8_test`: **OK** · `mistral5_sdsa_parity`: **OK** · `mistral5_kernels_parity`: **all passed**
  - `mx_vhead_parity 65536 5 3072`: **OK** · `mistral5_vhead_policy_test`: **OK** · `mistral5_kv_ensure_test`: **all passed**
- **Post-`c=8` Stress & API Checks:** Strict `response_format: json_schema` **PASS**, solo → `c=4` → `c=8` → solo greedy 32-row transition **PASS** (`258.1 tok/s` wall, 20/20 valid JSONL lines, 0 errors), Dynamic Vision & Tool Calling **PASS**.

---

## Good to Know (Honest Caveats)

- **Do NOT pin Basalt to P-cores only:** Restricting Basalt to P-cores drops DDR5 throughput from `74 GB/s` to `43 GB/s`. Keep `--pool-workers 21` across all cores.
- **Give it headroom to think:** Mistral 5 Nano Preview always thinks inside `[THINK]...[/THINK]` before answering. Pass `reasoning_effort: "low"` for snappy API replies, and give deep `high`/`max` essays or ~1M lookups generous `max_tokens` (`>= 1024–2048` for 1M lookup, `>= 12288` for long German legal/technical essays).
- **Keep `--vram-reserve-mib 384`:** Lowering it to `256` occasionally breaks cuBLAS initialization on 24 GB cards.
- **Multi-workload / secondary nodes:** Add `--lazy` alongside `--min-free-vram-mib 20000` if another GPU process may already hold VRAM at boot so `basalt serve` starts unloaded cleanly instead of retrying on startup.

---

## Quick Setup (Ubuntu / Olares One / 24 GB Blackwell Laptop)

### 1. Unlock full GPU power & CPU memory speed *(Olares One)*
```bash
sudo apt-get update && sudo apt-get install -y ioport
sudo cp configs/olares-perfmode.service configs/olares-cpu-perf.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service olares-cpu-perf.service
```

### 2. Build patched Basalt v4 (`v0.10.0+` @ `8d78deb50` + 7 upstream PRs + AVX2 Sparse `W_down` + 24 GB & Solo32 fixes)
```bash
git clone https://github.com/jesdga95/basalt.git /opt/basalt-mistral5
cd /opt/basalt-mistral5
git checkout 8d78deb50

git apply /path/to/patches/01-upstream-pr-stack-v4.patch
git apply /path/to/patches/02-batschu-avx2-sparse-wdown.patch
git apply /path/to/patches/03-batschu-24gb-rtx5090m-optimizations-v4.patch

cp /path/to/configs/mistral5-calibrated.profile /opt/basalt-mistral5/data/mistral5-calibrated.profile

# Create self-contained Python environment (uv recommended; or python3 -m venv + pip)
uv sync --frozen --python /usr/bin/python3

export PATH="/usr/local/cuda/bin:$PATH"
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_MODELS=mistral5 \
  -DBASALT_PYTHON_ENV=OFF
cmake --build build --target basalt basalt-bench basalt-device -j "$(nproc --ignore=2)"
/opt/basalt-mistral5/bin/basalt doctor --python /opt/basalt-mistral5/.venv/bin/python
```

### 3. Download the native MXFP4 model pack (`55.15 GiB`)
```bash
sudo mkdir -p /srv/models/basalt && sudo chown "$USER:$USER" /srv/models/basalt
curl -fL -C - -o /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt \
  "https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/resolve/main/Mistral-5-Nano-Preview-MXFP4.basalt"

echo "a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200  /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt" | sha256sum -c -
```

### 4. Start the service & verify
```bash
sudo mkdir -p /etc/llama
if [ ! -f /etc/llama/api-key ]; then
  openssl rand -hex 24 | sudo tee /etc/llama/api-key >/dev/null
  sudo chown "$USER:$USER" /etc/llama/api-key && sudo chmod 600 /etc/llama/api-key
fi

sudo cp configs/basalt-mistral5.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now basalt-mistral5.service
bash scripts/smoke-test.sh
```

---

## Copy-Paste AI-Agent Install Prompt

```text
Set up Mistral 5 Nano 95B-A7B (NemoChonk-Nano-95B-A7B-Preview) v4 (Basalt v0.10.0+ with #3827 SM120/AVX2 Sparse W_down, #3508 mx_vhead, and Solo32) on this 24 GB NVIDIA Blackwell + 96 GB RAM machine using the batschu AI Lab recipe:
https://github.com/batschu/Mistral-5-Nano-95B-A7B-RTX5090M-Basalt

Steps:
1. On Olares One, install ioport and enable configs/olares-perfmode.service (175 W GPU) and configs/olares-cpu-perf.service (CPU performance governor).
2. Clone https://github.com/jesdga95/basalt at commit 8d78deb50 into /opt/basalt-mistral5, apply patches/01-upstream-pr-stack-v4.patch, patches/02-batschu-avx2-sparse-wdown.patch, and patches/03-batschu-24gb-rtx5090m-optimizations-v4.patch, copy configs/mistral5-calibrated.profile to /opt/basalt-mistral5/data/, run `uv sync --frozen --python /usr/bin/python3`, and build bin/basalt (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=mistral5 -DBASALT_PYTHON_ENV=OFF).
3. Download jesdga/Mistral-5-Nano-Basalt -> /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt (55.15 GiB, verify SHA-256 a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200).
4. Create /etc/llama/api-key (chmod 600) if missing.
5. Install configs/basalt-mistral5.service to /etc/systemd/system/basalt-mistral5.service (keep LimitMEMLOCK=infinity, BASALT_M5_SOLO_VERIFY32=1, BASALT_M5_PROMPT_PASS=3 and the other BASALT_M5_* env vars, --expert-profile /opt/basalt-mistral5/data/mistral5-calibrated.profile, --kv int8, --max-context 1048576, --vision dynamic, --max-running 8, --vram-reserve-mib 384, --pool-workers 21; do not pin to P-cores), reload systemd, and start it.
6. Run scripts/smoke-test.sh to confirm /health, 1M context, vision, json_schema, sparse_down, mx_vhead, and clean responses.
```

---

## Credits

- **Model:** [Mistral AI — `NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ([@MistralAI](https://x.com/MistralAI))
- **Basalt Engine & Model Pack:** Jesús Gulfo ([@jesdga95](https://github.com/jesdga95) · [`jesdga95/basalt`](https://github.com/jesdga95/basalt) · [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt))
- **Upstream Basalt PR Contributors Stacked in v4:**
  - [@7catdev](https://github.com/7catdev) — PR [#3827](https://github.com/jesdga95/basalt/pull/3827) (unified column-major sparse `W_down`, persistent TMA `mx8_dense` prefill, SM120 Tensor-Core SDSA panels, 32-row decode fusions)
  - [@M4trixm4n](https://github.com/M4trixm4n) — PR [#3508](https://github.com/jesdga95/basalt/pull/3508) (`mx_vhead` two-stage MXFP8 verify head)
  - [@michaelw9999](https://github.com/michaelw9999) (Michael Wand) — PRs [#3841](https://github.com/jesdga95/basalt/pull/3841) (chunked ElasticArray VMM tail reclaim) & [#3842](https://github.com/jesdga95/basalt/pull/3842) (evict stale CUDA graphs & trim graph pool), plus [#3505](https://github.com/jesdga95/basalt/pull/3505) *(merged upstream)*
  - [@woodsonl](https://github.com/woodsonl) (Lance Woodson) — PR [#3806](https://github.com/jesdga95/basalt/pull/3806) (fused prompt router BF16 split)
  - [@rezin77](https://github.com/rezin77) — PR [#3239](https://github.com/jesdga95/basalt/pull/3239) (contiguous MXFP4 expert staging)
  - [@bold84](https://github.com/bold84) (Benjamin Oldenburg) & [@giveen](https://github.com/giveen) — PR [#3213](https://github.com/jesdga95/basalt/pull/3213) (`--kv-pool` floors)
- **Key Upstream `main` Contributors Merged in `v0.10.0+` (`8d78deb50`):**
  - [@slow4cyl](https://github.com/slow4cyl) ([#3678](https://github.com/jesdga95/basalt/pull/3678)), Kang Zhou ([#3308](https://github.com/jesdga95/basalt/pull/3308)), [@jamessmhong-droid](https://github.com/jamessmhong-droid) ([#3584](https://github.com/jesdga95/basalt/pull/3584)), Naveen Jetty ([#3748](https://github.com/jesdga95/basalt/pull/3748)), [@shear99](https://github.com/shear99) ([#3314](https://github.com/jesdga95/basalt/pull/3314), [#3315](https://github.com/jesdga95/basalt/pull/3315)), [@boernerpascal](https://github.com/boernerpascal) ([#3172](https://github.com/jesdga95/basalt/pull/3172))
- **Prior v2/v3 Contributors & Archived Experiments:** [@Noir-Lime](https://github.com/Noir-Lime), [@canyn-8](https://github.com/canyn-8), [@cumc03](https://github.com/cumc03), [@cxfcxf](https://github.com/cxfcxf) (PR [#3303](https://github.com/jesdga95/basalt/pull/3303)), [@KurrynDev13](https://github.com/KurrynDev13) ([`Basalt-Ada#81`](https://github.com/KurrynDev13/Basalt-Ada/pull/81))
- **Comparison Engines Tested / Audited:** Valeriy Selitskiy ([@WaveCut](https://x.com/WaveCut) · [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)), Georgi Gerganov ([@ggerganov](https://x.com/ggerganov) · [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)), [`V3sr/chonk.cpp`](https://github.com/V3sr/chonk.cpp), [`Brontir/NInferno`](https://github.com/Brontir/NInferno), [`RubenTorney/Strata`](https://github.com/RubenTorney/Strata), [`mw00/project-maya`](https://github.com/mw00/project-maya)
- **AVX2 Sparse `W_down` Kernel, 24 GB & Solo32 Patches, Calibrated Profile & Benchmarks:** [batschu AI Lab](https://batschu.com) ([@ZWc2i569131](https://x.com/ZWc2i569131))
