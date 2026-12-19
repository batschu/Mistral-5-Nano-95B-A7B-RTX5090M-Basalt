# Mistral 5 Nano (95B) on a 24 GB RTX 5090M — v2

A practical, reproducible setup for running **Mistral 5 Nano Preview** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) at full native **MXFP4** quality on a single **24 GB RTX 5090 Laptop GPU + 96 GB DDR5** (tested on an Olares One — works on any 24 GB Blackwell laptop or mini-PC).

- **Live Recipe & Benchmarks:** https://batschu.com/recipes/mistral-5-nano-95b-a7b-rtx5090m/
- **Model:** 95.2B total / 6.7B active MoE · Native MXFP4 weights (zero extra quantization loss) · Vision · 1M context
- **Engine (v2):** [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `main` (`e2c1fa7a`, +101 commits over v0.9.0) + **12 upstream PRs** + **our 5 custom 24 GB fixes & calibrated expert profile** ([`patches/`](patches/))

---

## What's New in v2 (Dec 19, 2026)

Rebasing onto Basalt `e2c1fa7a` (router-before-mixer launch, batch PDL, two-level sparse indexer top-k, batched H2D prompt staging, balanced multi-chunk passes) and stacking 12 bit-exact upstream PRs (`#3239`, `#3225`, `#3280`, `#3279`, `#3324`, `#3299`, `#3271`, `#3078`, `#3213`, `#3314`, `#3315`, `#3303`) plus our calibrated expert start profile delivers major **100% lossless** gains — especially on **long contexts (64K–1M)**, **cold TTFT**, and **8-stream concurrency**:

| Metric (100% Lossless · Native MXFP4 · INT8 KV) | v1 (`72a72749`) | **v2 (`e2c1fa7a` + 12 PRs)** | Delta |
| --- | ---: | ---: | ---: |
| **Structured / Code Decode** (`basalt-bench`) | 246–248 tok/s | **250 tok/s** | **+1–2%** |
| **Chat / Prose Decode** (`conv` / `prose`) | 145–152 tok/s | **154–160 tok/s** | **+5–6%** |
| **Cold Request TTFT** (Python, `t=0`) | 433.5 ms | **277.6 ms** | **−36.0%** |
| **8 Parallel Streams (`c=8`)** | 403–423 tok/s | **426.5 tok/s** *(53.3/stream)* | **+5.8%** *(A/B)* |
| **64K Document Decode** (Needle PASS) | 137 tok/s | **156.3 tok/s** | **+14.1%** |
| **256K Document Decode** (Needle PASS) | 145 tok/s | **178.4 tok/s** *(5,714 pp)* | **+23.0%** |
| **512K Document Decode** (Needle PASS) | 125 tok/s | **162.7 tok/s** *(4,362 pp)* | **+30.2%** |
| **~1M Document (933K tok)** | 104 tok/s *(2,571 pp)* | **118.7 tok/s** *(2,840 pp)* | **+14.1% dec / +10.5% pp** |
| **RAM Used at ~1M Context** | 63.0 GiB | **57.0 GiB** | **−6.0 GiB** |
| **API / Vision Additions** | — | Strict `json_schema` (`#3314`) + WebP/EXIF Vision fix (`#3315`) | **PASS** |

---

## Which Engine Is Fastest? (Cross-Engine Sweep · Dec 19, 2026)

We benchmarked our v2 build on the **Olares One** (RTX 5090M 24 GB @ 175 W, Core Ultra 9 275HX, 96 GB DDR5-5600) and audited all competing GitHub engines/forks released for Mistral 5 Nano (`basalt` stock PR `#3340`, `ninfer-all`, `chonk.cpp`, `NInferno`, `Strata`, `Project Maya`, `llama.cpp`):

| Engine | Context | Chat / Prose | Structured / Code | 64K Prompt Read | Notes |
| --- | :---: | ---: | ---: | ---: | --- |
| **Basalt v2 (Our 24 GB Build)** | **1M** | **154–160 tok/s** | **250 tok/s** | **6,926–7,041 tok/s** | **Winner** — lossless MXFP4, +14–30% long ctx, −36% TTFT |
| Basalt v0.9.0 Stock (`community-1`, PR `#3340`) | 59K | 143–153 tok/s | 229–234 tok/s | 6,667–6,685 tok/s | Identical Olares One; starves MTP drafter & no Elastic 1M |
| Basalt v0.9.0 Stock (`--max-context 1M`) | 1M | 131–132 tok/s | 228 tok/s | 6,661 tok/s | Locks 6.5 GB VRAM upfront (−15% chat speed) |
| **NInfer-all** (`2026-12-18/19`, MTP) | 64K | 109 tok/s | 109 tok/s | 3,634 tok/s | 4.6 GB fixed workspace limits 24 GB expert cache |
| **`llama.cpp`** (PR `#35028`, P-cores) | 32K | 32 tok/s | 32 tok/s | 452 tok/s *(8K)* | Static layer offload (only 4 MoE layers fit) |

*(Other 24 GB community engines — `V3sr/chonk.cpp` ~112–134 tok/s on 4090, `Brontir/NInferno` 44–64 tok/s on 4090, `RubenTorney/Strata` ~132 tok/s, `mw00/project-maya` 84–97 tok/s on 24 GB — also remain well behind patched Basalt on Blackwell.)*

---

## What We Fixed & Tuned for 24 GB GPUs

Our v2 patch set ([`patches/`](patches/)) layers cleanly onto Basalt `e2c1fa7a` (verified 0-diff reproducible):

1. **Pin all `512 / 512` MTP drafter experts on GPU (`BASALT_M5_MTP_WEIGHT=3.15`)** — prevents stock Basalt from evicting 164–287 drafter experts on 24 GB, holding structured acceptance at **85–86%** (`250 tok/s`).
2. **Elastic 1M context (`BASALT_M5_STARTUP_KV_CAP=32768`)** — reserves only 32K upfront (keeping **17.24 GiB** for experts) and expands elastically up to 1M via VMM lend when long prompts arrive.
3. **Automatic VRAM recovery (`kv_room_wanted` / `kv_room_take` + `kv_trim` reclaim)** — moves idle long conversations out of VRAM after 15 s so full speed returns with zero restart.
4. **Calibrated expert start profile (`configs/mistral5-calibrated.profile`) + fast cache adaptation (`ADMIT_USES=1`, `HALF_LIFE=128`, `ADMIT_MARGIN=1`)** — GPU expert hit rate reaches **94.7%** even with only 37% of experts in VRAM, cutting cold-start Python TTFT by **−36%** (`433.5 → 277.6 ms`) and using upstream `#3285`'s balanced 3-chunk passes (`BASALT_M5_PROMPT_PASS=3`, faster 64K wall clock + 1.13 GiB less VRAM lend).
5. **CPU `performance` governor + `--pool-workers 21`** — lifts DDR5 bandwidth to **81.8 GB/s** (`72.6–74.0 GB/s` sustained across 21 workers, ~89–90% of physical dual-channel DDR5 peak).

### Optional Flags Evaluated (Included in Binary, OFF by Default)

We also ported and A/B-benchmarked three community ideas so you know exactly when they help (and when they don't):

- **Opt-in `--kv-resident N` (PR `#3303`, lossless, OFF by default):** Streams sparse KV rows past position `N` from pinned RAM. At **933K (`~1M`)**, `--kv-resident 32768` passed the needle test (`QUARTZ-HARBOR-6042`) at **119.4 tok/s** decode (`2,646 tok/s` prefill). However, at 64K / 256K / 512K our standard Elastic VRAM KV (`--kv-resident 0`) was faster across the board (`156 / 178 / 163 tok/s` vs `144 / 171 / 137 tok/s`) because PCIe KV gathers compete with the 82 GB/s DDR5 bus used by CPU experts. Keep OFF by default; enable `--kv-resident 32768` only if you serve multiple simultaneous ultra-long contexts.
- **Opt-in `--route-tail-skip R` (ported from `KurrynDev13/Basalt-Ada#81`, LOSSY, OFF by default):** Drops off-card experts ranked `>= R` (of 10). At `R=4`, it cuts CPU miss time by **−70%** (`7.70 s → 2.33 s`, dropping 84.7% of misses / 7.9% of all entries) and passed 5/5 on our strict `effort=max` audit + 0/6 CJK leaks, yielding **171 tok/s** `conv` (`+6.9%`), **260 tok/s** `struct` (`+4.0%`), and **161 tok/s** `prose` (`+4.5%`). Because our lossless v2 already hits ~94% GPU residency inside the 175 W TDP ceiling, the extra +4–7% does not justify lossy routing as default — so it stays **strictly OFF by default**.
- **Why we skipped hybrid PCIe-DMA + CPU miss splitting (from `ninfer-all`):** Our per-layer miss histogram confirmed 36% of layer calls have ≥ 2 unique misses, *but* Basalt's 21 CPU workers already pull **72.6–74.0 GB/s** out of the Olares One's **81.9 GB/s** physical dual-channel DDR5 bus. Since PCIe H2D DMA shares the exact same DRAM controller on a single-socket laptop CPU, splitting misses across DMA + CPU hits a ~1–2% physical ceiling — unlike multi-channel EPYC servers where DMA unlocks spare memory bandwidth.

---

## Real-World Performance & Quality (v2 Lossless Default)

All live tests ran against the production OpenAI API (`:8080`, 1M context, `--kv int8`, `--vision dynamic`, `--expert-profile mistral5-calibrated.profile`):

### Speed

| Workload | Speed (v2 Lossless) | Power / Temp |
| --- | ---: | --- |
| `basalt-bench` (`conv` / `prose` / `struct`) | **160 / 154 / 250 tok/s** | 175 W limit |
| Live Python coding (`t=0` / `t=1.0`, cold TTFT **278 ms**) | **182.7 / 158.4 tok/s** | 149–153 W · 66–68 °C |
| Live German technical prose (`t=0`) | **149.9 tok/s** | 145 W · 67 °C |
| 4 parallel users (`c=4`) | **305.0 tok/s** *(76.2 / stream)* | 140–151 W · 68 °C |
| 8 parallel users (`c=8`) | **426.5 tok/s** *(53.3 / stream)* | 169 W · 70 °C |
| 64K document + needle recall | **6,747 tok/s** read · **156.3 tok/s** decode | **PASS** (`9.0 s` TTFT) |
| 256K document + needle recall | **5,714 tok/s** read · **178.4 tok/s** decode | **PASS** (`42.7 s` TTFT) |
| 512K document + needle recall | **4,362 tok/s** read · **162.7 tok/s** decode | **PASS** (`111.7 s` TTFT) |
| ~1M document (933K tokens) | **2,840 tok/s** read · **118.7 tok/s** decode | 22.8 GB VRAM · 57.0 GB RAM *(119.4 tok/s PASS w/ `--kv-resident 32768`)* |

### Quality & API Verification

- **Zero extra quantization loss:** Native MXFP4 + `--kv int8` (KLD `0.0048`, `97.48%` BF16 top-1 agreement). All 6 CUDA/KV/ring/store parity suites (`mistral5_kernels_parity`, `mistral5_store_rows_parity`, `mistral5_sdsa_parity`, `mistral5_cell_image_test`, `mistral5_ring_test`, `mmvq_mx_parity`) **100% PASS**.
- **Clean German output:** **0/6** stray CJK/Hanzi characters in both answers and thinking blocks across everyday German prompts (`132–154 tok/s`).
- **Strict `response_format: json_schema` (`PR #3314`):** **PASS** (schema injected cleanly into `[MODEL_SETTINGS]`).
- **Vision (`--vision dynamic`, `PR #3315`):** **PASS** on WebP + PNG shapes/OCR/charts/multi-turn.
- **Tool Calling:** Clean function calling (`780 ms`) and **0 spurious tool calls** on plain math/chat.

---

## Good to Know (Honest Caveats)

- **Do NOT pin Basalt to P-cores only:** Restricting Basalt to P-cores drops DDR5 throughput from `74 GB/s` to `43 GB/s`. Keep `--pool-workers 21` across all cores.
- **Give it headroom to think:** Mistral 5 Nano Preview always thinks inside `[THINK]...[/THINK]` before answering. Pass `reasoning_effort: "low"` for snappy API replies, and give deep `high`/`max` essays or ~1M lookups generous `max_tokens` (`>= 1024–2048` for 1M lookup, `>= 12288` for long German legal/technical essays).
- **Keep `--vram-reserve-mib 384`:** Lowering it to `256` occasionally breaks cuBLAS initialization on 24 GB cards.

---

## Quick Setup (Ubuntu / Olares One / 24 GB Blackwell Laptop)

### 1. Unlock full GPU power & CPU memory speed *(Olares One)*
```bash
sudo apt-get update && sudo apt-get install -y ioport
sudo cp configs/olares-perfmode.service configs/olares-cpu-perf.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service olares-cpu-perf.service
```

### 2. Build patched Basalt v2 (`e2c1fa7a` + 12 upstream PRs + 24 GB fixes)
```bash
git clone https://github.com/jesdga95/basalt.git /opt/basalt-mistral5
cd /opt/basalt-mistral5
git checkout e2c1fa7a

git apply /path/to/patches/01-upstream-pr-stack-v2.patch
git apply /path/to/patches/02-batschu-24gb-rtx5090m-optimizations-v2.patch
git apply /path/to/patches/03-upstream-pr-3303-kv-resident.patch      # optional: --kv-resident N
git apply /path/to/patches/04-opt-in-route-tail-skip.patch           # optional: --route-tail-skip R (OFF by default)

cp /path/to/configs/mistral5-calibrated.profile /opt/basalt-mistral5/data/mistral5-calibrated.profile

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r serve/requirements.txt

export PATH="/usr/local/cuda/bin:$PATH"
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_MODELS=mistral5 \
  -DBASALT_PYTHON_ENV=OFF
cmake --build build --target basalt basalt-bench -j "$(nproc --ignore=2)"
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
Set up Mistral 5 Nano 95B-A7B (NemoChonk-Nano-95B-A7B-Preview) v2 on this 24 GB NVIDIA Blackwell + 96 GB RAM machine using the batschu AI Lab recipe:
https://github.com/batschu/Mistral-5-Nano-95B-A7B-RTX5090M-Basalt

Steps:
1. On Olares One, install ioport and enable configs/olares-perfmode.service (175 W GPU) and configs/olares-cpu-perf.service (CPU performance governor).
2. Clone https://github.com/jesdga95/basalt at commit e2c1fa7a into /opt/basalt-mistral5, apply patches/01-upstream-pr-stack-v2.patch, patches/02-batschu-24gb-rtx5090m-optimizations-v2.patch, patches/03-upstream-pr-3303-kv-resident.patch, and patches/04-opt-in-route-tail-skip.patch, copy configs/mistral5-calibrated.profile to /opt/basalt-mistral5/data/, create .venv, and build bin/basalt (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=mistral5 -DBASALT_PYTHON_ENV=OFF).
3. Download jesdga/Mistral-5-Nano-Basalt -> /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt (55.15 GiB, verify SHA-256 a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200).
4. Create /etc/llama/api-key (chmod 600) if missing.
5. Install configs/basalt-mistral5.service to /etc/systemd/system/basalt-mistral5.service (keep LimitMEMLOCK=infinity, BASALT_M5_PROMPT_PASS=3 and the other BASALT_M5_* env vars, --expert-profile /opt/basalt-mistral5/data/mistral5-calibrated.profile, --kv int8, --max-context 1048576, --vision dynamic, --max-running 8, --vram-reserve-mib 384, --pool-workers 21; do not pin to P-cores), reload systemd, and start it.
6. Run scripts/smoke-test.sh to confirm /health, 1M context, vision, json_schema, and clean responses.
```

---

## Credits

- **Model:** [Mistral AI — `NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ([@MistralAI](https://x.com/MistralAI))
- **Basalt Engine & Model Pack:** Jesús Gulfo ([@jesdga95](https://github.com/jesdga95) · [`jesdga95/basalt`](https://github.com/jesdga95/basalt) · [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt))
- **Upstream Basalt PR Contributors Stacked in v2:**
  - [@rezin77](https://github.com/rezin77) — PRs [#3206](https://github.com/jesdga95/basalt/pull/3206), [#3225](https://github.com/jesdga95/basalt/pull/3225), [#3239](https://github.com/jesdga95/basalt/pull/3239), [#3280](https://github.com/jesdga95/basalt/pull/3280)
  - [@Noir-Lime](https://github.com/Noir-Lime) (James Zhao) — PRs [#3078](https://github.com/jesdga95/basalt/pull/3078), [#3279](https://github.com/jesdga95/basalt/pull/3279), [#3324](https://github.com/jesdga95/basalt/pull/3324)
  - [@canyn-8](https://github.com/canyn-8) — PRs [#3299](https://github.com/jesdga95/basalt/pull/3299), [#3306](https://github.com/jesdga95/basalt/pull/3306)
  - [@cumc03](https://github.com/cumc03) — PR [#3271](https://github.com/jesdga95/basalt/pull/3271)
  - [@cxfcxf](https://github.com/cxfcxf) — PR [#3303](https://github.com/jesdga95/basalt/pull/3303)
  - [@shear99](https://github.com/shear99) — PRs [#3314](https://github.com/jesdga95/basalt/pull/3314), [#3315](https://github.com/jesdga95/basalt/pull/3315)
  - [@bold84](https://github.com/bold84) (Benjamin Oldenburg) — PR [#3213](https://github.com/jesdga95/basalt/pull/3213)
  - [@boernerpascal](https://github.com/boernerpascal) (Pascal Börner) — PR [#3172](https://github.com/jesdga95/basalt/pull/3172) & [@giveen](https://github.com/giveen) — PRs [#3207](https://github.com/jesdga95/basalt/pull/3207), [#3208](https://github.com/jesdga95/basalt/pull/3208) *(merged in `e2c1fa7a`)*
- **Opt-in `--route-tail-skip` Port:** [@KurrynDev13](https://github.com/KurrynDev13) ([`Basalt-Ada#81`](https://github.com/KurrynDev13/Basalt-Ada/pull/81))
- **Comparison Engines Tested / Audited:** Valeriy Selitskiy ([@WaveCut](https://x.com/WaveCut) · [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)), Georgi Gerganov ([@ggerganov](https://x.com/ggerganov) · [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)), [`V3sr/chonk.cpp`](https://github.com/V3sr/chonk.cpp), [`Brontir/NInferno`](https://github.com/Brontir/NInferno), [`RubenTorney/Strata`](https://github.com/RubenTorney/Strata), [`mw00/project-maya`](https://github.com/mw00/project-maya)
- **24 GB Patches, Calibrated Profile & Benchmarks:** [batschu AI Lab](https://batschu.com) ([@ZWc2i569131](https://x.com/ZWc2i569131))
