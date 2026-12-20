# Mistral 5 Nano (95B) on a 24 GB RTX 5090M — v3

A practical, reproducible setup for running **Mistral 5 Nano Preview** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) at full native **MXFP4** quality on a single **24 GB RTX 5090 Laptop GPU + 96 GB DDR5** (tested on an Olares One — works on any 24 GB Blackwell laptop or mini-PC).

- **Live Recipe & Benchmarks:** https://batschu.com/recipes/mistral-5-nano-95b-a7b-rtx5090m/
- **Model:** 95.2B total / 6.7B active MoE · Native MXFP4 weights (zero extra quantization loss) · Vision · 1M context
- **Engine (v3):** [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `main` (`4b20ddcfc`, **`v0.10.0` + 176 commits over v2**) + **9 open upstream PRs** (incl. **#3508 `mx_vhead`** & **#3529**) + **our 24 GB RTX 5090M fixes & calibrated expert profile** ([`patches/`](patches/))

---

## What's New in v3 (Dec 20, 2026)

Rebasing onto **Basalt `v0.10.0+` (`4b20ddcfc`)** brings upstream's new **MXFP4 prefill expert GEMMs** (32-token tiles, 2 CTAs/SM, 96-token blocks, dead-tail skipping), merged Mistral 5 prompt-workspace/JSON/vision/dashboard fixes (`#3273`, `#3314`, `#3315`, `#3390`), and Muse Glimmer 1.5 / `--kv-disk` support. Stacking the refreshed open kernel PRs (`#3239`, `#3225`, `#3280`, `#3324`, `#3299`, `#3213`, `#3271`), **`#3529`** (preserve GPU expert homes when prompt staging cannot fit), and **`#3508` (`mx_vhead` — 2-bit tensor-core LM-head screening with 0-ULP exact rescoring)** delivers another **+5% to +7% lossless gain across every single `basalt-bench` discipline** (and **+11–12% on live German prose & JSON**) while trading only 3 resident experts per layer (`187 → 184 / 512`) for the 240 MiB verify-head proxy:

| Metric (100% Lossless · Native MXFP4 · INT8 KV) | v1 (`72a72749`) | v2 (`e2c1fa7a`) | **v3 (`4b20ddcfc` + `mx_vhead`)** | Delta (v3 vs v2) |
| --- | ---: | ---: | ---: | ---: |
| **16K Prompt Prefill** (`basalt-bench pp16384`, A/B) | 6,356 tok/s | 6,473 tok/s | **6,799 tok/s** | **+5.0%** |
| **Chat Decode** (`basalt-bench tg conv`, A/B) | 152 tok/s | 159.8 tok/s | **170.2 tok/s** | **+6.5%** |
| **Structured / Code Decode** (`basalt-bench tg struct`, A/B) | 246 tok/s | 246.7 tok/s | **263.9 tok/s** | **+7.0%** |
| **Prose Decode** (`basalt-bench tg prose`, A/B) | 145 tok/s | 152.3 tok/s | **159.9 tok/s** | **+5.0%** |
| **Live OpenAI API Mean (`t=0.0`, 3 prompts)** | — | 161.7 tok/s | **169.7 tok/s** | **+5.0%** |
| **Live German Technical Prose (`t=0.0`)** | 132–145 tok/s | 149.9 tok/s | **167.9 tok/s** | **+12.0%** |
| **Live Structured JSON (`t=0.0`)** | — | 152.3 tok/s | **168.8 tok/s** | **+10.8%** |
| **Cold Request TTFT** (Python, `t=0.0`) | 433.5 ms | 277.6 ms | **271.4 ms** | **−2.2%** *(−37% vs v1)* |
| **Live OpenAI API Mean (`t=1.0`, 3 prompts)** | — | 143.0 tok/s | **146.0 tok/s** | **+2.1%** |

*(3-arm A/B control on the exact same `v3` binary with `BASALT_M5_NO_VHEAD=1` scored `165.2 / 237.9 / 156.5 tok/s` vs **`170.2 / 263.9 / 159.9 tok/s`** with `mx_vhead` enabled — see [`results/v3_bench_ab.txt`](results/v3_bench_ab.txt). Full v2 long-context 64K–1M haystack benchmarks remain in [`results/`](results/).)*

---

## Which Engine Is Fastest? (Cross-Engine Sweep)

Benchmarked on the **Olares One** (RTX 5090M 24 GB @ 175 W, Core Ultra 9 275HX, 96 GB DDR5-5600) against all competing GitHub engines/forks released for Mistral 5 Nano (`basalt` stock PR `#3340`, `ninfer-all`, `chonk.cpp`, `NInferno`, `Strata`, `Project Maya`, `llama.cpp`):

| Engine | Context | Chat / Prose | Structured / Code | 16K–64K Prompt Read | Notes |
| --- | :---: | ---: | ---: | ---: | --- |
| **Basalt v3 (v0.10.0+ · Our 24 GB Build)** | **1M** | **160–170 tok/s** | **264 tok/s** | **6,799–7,041 tok/s** | **Winner** — lossless MXFP4, `mx_vhead` 2-stage head, Elastic 1M |
| Basalt v2 (`e2c1fa7a` + 12 PRs) | 1M | 152–160 tok/s | 247–250 tok/s | 6,473–6,926 tok/s | Previous release (still archived in `patches/`) |
| Basalt v0.9.0 Stock (`community-1`, PR `#3340`) | 59K | 143–153 tok/s | 229–234 tok/s | 6,667–6,685 tok/s | Identical Olares One; starves MTP drafter & no Elastic 1M |
| Basalt v0.9.0 Stock (`--max-context 1M`) | 1M | 131–132 tok/s | 228 tok/s | 6,661 tok/s | Locks 6.5 GB VRAM upfront (−15% chat speed) |
| **NInfer-all** (`2026-12-18/19`, MTP) | 64K | 109 tok/s | 109 tok/s | 3,634 tok/s | 4.6 GB fixed workspace limits 24 GB expert cache |
| **`llama.cpp`** (PR `#35028`, P-cores) | 32K | 32 tok/s | 32 tok/s | 452 tok/s *(8K)* | Static layer offload (only 4 MoE layers fit) |

*(Other 24 GB community engines — `V3sr/chonk.cpp` ~112–134 tok/s on 4090, `Brontir/NInferno` 44–64 tok/s on 4090, `RubenTorney/Strata` ~132 tok/s, `mw00/project-maya` 84–97 tok/s on 24 GB — remain well behind patched Basalt on Blackwell.)*

---

## What We Fixed & Tuned for 24 GB GPUs

Our v3 patch set ([`patches/`](patches/)) layers cleanly onto Basalt **`4b20ddcfc` (`v0.10.0+`)** (verified **0-line diff** reproducible via `git apply`):

1. **Two-stage MXFP8 verify head (`#3508 mx_vhead`) integrated with Elastic 1M KV** — screens Mistral 5 Nano's 262,144-row LM head with a 240 MiB 2-bit int8 tensor-core proxy and rescores top candidates at 0-ULP FP16/MXFP8 precision (**2.61× faster at T=1, 2.17× at T=4** on RTX 5090M). Our `tier_need` hook wires `vhead_proxy_fits()` to the elastic 32K startup budget so `mx_vhead` stays active even with `--max-context 1048576` (toggle off anytime via `BASALT_M5_NO_VHEAD=1`).
2. **Pin all `512 / 512` MTP drafter experts on GPU (`BASALT_M5_MTP_WEIGHT=3.15`)** — prevents stock Basalt from evicting drafter experts on 24 GB, holding structured acceptance at **86.2%** (**264 tok/s**).
3. **Elastic 1M context (`BASALT_M5_STARTUP_KV_CAP=32768`)** — reserves only 32K upfront (keeping **16.61 GiB / 184 of 512 experts/layer** in VRAM alongside `mx_vhead`) and expands elastically up to 1M via VMM lend when long prompts arrive.
4. **Automatic VRAM recovery (`kv_room_wanted` / `kv_room_take` + `kv_trim` reclaim)** — moves idle long conversations out of VRAM after 15 s so full speed returns with zero restart.
5. **Calibrated expert start profile (`configs/mistral5-calibrated.profile`) + fast cache adaptation (`ADMIT_USES=1`, `HALF_LIFE=128`, `ADMIT_MARGIN=1`) + `BASALT_M5_PROMPT_PASS=3`** — GPU expert hit rate reaches **~95%**, cutting cold-start Python TTFT to **271.4 ms** while keeping long-prompt staging fast.
6. **CPU `performance` governor + `--pool-workers 21`** — lifts DDR5 bandwidth to **81.8 GB/s** (`72.6–74.0 GB/s` sustained across 21 workers, ~89–90% of physical dual-channel DDR5 peak).
7. **Optional `--before-load CMD` hook** — exposes Basalt's internal `before_load` server hook on the CLI so multi-workload nodes can drain/preempt image/video workers cleanly before loading Mistral 5.

### Optional v2 Experiments (Archived in `patches/`, OFF by Default)

- **`--kv-resident N` (PR `#3303`, lossless):** Tested in v2 (`119.4 tok/s` needle PASS at 933K, but slower than standard Elastic VRAM KV at 64K–512K due to DDR5 bus contention with CPU experts). Archived in `patches/03-upstream-pr-3303-kv-resident.patch` (for v2 base).
- **`--route-tail-skip R` (ported from `KurrynDev13/Basalt-Ada#81`, LOSSY):** In v2, lossy `R=4` reached `171 / 260 / 161 tok/s` by dropping ~8% of routed expert entries. With **v3 lossless (`170 / 264 / 160 tok/s`)**, lossless native MXFP4 now matches or beats v2 lossy routing with **zero quality compromise**!

---

## Real-World Performance & Quality (v3 Lossless Default)

All live tests ran against the production OpenAI API (`:8080`, 1M context, `--kv int8`, `--vision dynamic`, `--expert-profile mistral5-calibrated.profile`):

### Speed

| Workload | Speed (v3 Lossless) | Power / Temp |
| --- | ---: | --- |
| `basalt-bench` (`conv` / `prose` / `struct` / `pp16384`) | **170.2 / 159.9 / 263.9 / 6,799 tok/s** | 175 W limit |
| Live Python coding (`t=0.0` / `t=1.0`, cold TTFT **271 ms**) | **172.4 / 155.7 tok/s** | 154 W · 57–63 °C |
| Live German technical prose (`t=0.0` / `t=1.0`) | **167.9 / 133.7 tok/s** | 143 W · 59–64 °C |
| Live Structured JSON (`t=0.0` / `t=1.0`) | **168.8 / 148.5 tok/s** | 148–162 W · 62–65 °C |
| 4 parallel users (`c=4`) | **300.0 tok/s** *(75.0 / stream)* | 140 W · 65 °C |
| 8 parallel users (`c=8`) | **410.7 tok/s** *(51.3 / stream)* | 143 W · 67 °C |
| 64K / 256K / 512K document needle recall *(v2 baseline)* | **156.3 / 178.4 / 162.7 tok/s** | **PASS** *(6,747 / 5,714 / 4,362 pp)* |
| ~1M document (933K tokens) *(v2 baseline)* | **2,840 tok/s** read · **118.7 tok/s** decode | 22.8 GB VRAM · 57.0 GB RAM |

### Quality & CUDA Parity Verification

- **Zero extra quantization loss:** Native MXFP4 + `--kv int8` (KLD `0.0048`, `97.48%` BF16 top-1 agreement).
- **All 5 v3 unit & CUDA parity suites (`sm_120`) 100% PASS:**
  - `mistral5_vhead_policy_test`: **OK**
  - `mx_vhead_parity 65536 5 3072`: **0 / 9,587,712** level mismatches, **0** scale mismatches, `missed=0 off=0 argmax=0 wbad=0 skip=0 graph=0` (`x2.61` at `T=1`, `x2.17` at `T=4`)
  - `mistral5_store_rows_parity`: **all passed** (bitwise identical)
  - `mistral5_ring_test`: **OK** (`32,768` visits)
  - `mistral5_kernels_parity`: **all passed**
- **Strict `response_format: json_schema` (`#3314`), Dynamic Vision (`#3315`), Tool Calling & Clean German (0/6 CJK leaks):** **PASS**.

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

### 2. Build patched Basalt v3 (`v0.10.0+` @ `4b20ddcfc` + 9 upstream PRs + 24 GB fixes)
```bash
git clone https://github.com/jesdga95/basalt.git /opt/basalt-mistral5
cd /opt/basalt-mistral5
git checkout 4b20ddcfc

git apply /path/to/patches/01-upstream-pr-stack-v3.patch
git apply /path/to/patches/02-batschu-24gb-rtx5090m-optimizations-v3.patch

cp /path/to/configs/mistral5-calibrated.profile /opt/basalt-mistral5/data/mistral5-calibrated.profile

# Create self-contained Python environment (uv recommended; or python3 -m venv + pip)
uv sync --frozen --python /usr/bin/python3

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
Set up Mistral 5 Nano 95B-A7B (NemoChonk-Nano-95B-A7B-Preview) v3 (Basalt v0.10.0+ with mx_vhead) on this 24 GB NVIDIA Blackwell + 96 GB RAM machine using the batschu AI Lab recipe:
https://github.com/batschu/Mistral-5-Nano-95B-A7B-RTX5090M-Basalt

Steps:
1. On Olares One, install ioport and enable configs/olares-perfmode.service (175 W GPU) and configs/olares-cpu-perf.service (CPU performance governor).
2. Clone https://github.com/jesdga95/basalt at commit 4b20ddcfc into /opt/basalt-mistral5, apply patches/01-upstream-pr-stack-v3.patch and patches/02-batschu-24gb-rtx5090m-optimizations-v3.patch, copy configs/mistral5-calibrated.profile to /opt/basalt-mistral5/data/, run `uv sync --frozen --python /usr/bin/python3`, and build bin/basalt (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=mistral5 -DBASALT_PYTHON_ENV=OFF).
3. Download jesdga/Mistral-5-Nano-Basalt -> /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt (55.15 GiB, verify SHA-256 a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200).
4. Create /etc/llama/api-key (chmod 600) if missing.
5. Install configs/basalt-mistral5.service to /etc/systemd/system/basalt-mistral5.service (keep LimitMEMLOCK=infinity, BASALT_M5_PROMPT_PASS=3 and the other BASALT_M5_* env vars, --expert-profile /opt/basalt-mistral5/data/mistral5-calibrated.profile, --kv int8, --max-context 1048576, --vision dynamic, --max-running 8, --vram-reserve-mib 384, --pool-workers 21; do not pin to P-cores), reload systemd, and start it.
6. Run scripts/smoke-test.sh to confirm /health, 1M context, vision, json_schema, mx_vhead, and clean responses.
```

---

## Credits

- **Model:** [Mistral AI — `NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ([@MistralAI](https://x.com/MistralAI))
- **Basalt Engine & Model Pack:** Jesús Gulfo ([@jesdga95](https://github.com/jesdga95) · [`jesdga95/basalt`](https://github.com/jesdga95/basalt) · [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt))
- **Upstream Basalt PR Contributors Stacked in v3:**
  - [@M4trixm4n](https://github.com/M4trixm4n) — PR [#3508](https://github.com/jesdga95/basalt/pull/3508) (`mx_vhead` two-stage MXFP8 verify head)
  - [@giveen](https://github.com/giveen) — PR [#3529](https://github.com/jesdga95/basalt/pull/3529) (preserve GPU expert homes on tight prompt staging), plus [#3207](https://github.com/jesdga95/basalt/pull/3207), [#3208](https://github.com/jesdga95/basalt/pull/3208) *(merged upstream)*
  - [@rezin77](https://github.com/rezin77) — PRs [#3225](https://github.com/jesdga95/basalt/pull/3225), [#3239](https://github.com/jesdga95/basalt/pull/3239), [#3280](https://github.com/jesdga95/basalt/pull/3280) *(plus [#3206](https://github.com/jesdga95/basalt/pull/3206) merged upstream)*
  - [@Noir-Lime](https://github.com/Noir-Lime) (James Zhao) — PR [#3324](https://github.com/jesdga95/basalt/pull/3324) *(plus [#3078](https://github.com/jesdga95/basalt/pull/3078) / [#3279](https://github.com/jesdga95/basalt/pull/3279))*
  - [@canyn-8](https://github.com/canyn-8) — PR [#3299](https://github.com/jesdga95/basalt/pull/3299) *(plus [#3306](https://github.com/jesdga95/basalt/pull/3306) merged upstream)*
  - [@cumc03](https://github.com/cumc03) — PR [#3271](https://github.com/jesdga95/basalt/pull/3271)
  - [@bold84](https://github.com/bold84) (Benjamin Oldenburg) — PR [#3213](https://github.com/jesdga95/basalt/pull/3213)
  - [@shear99](https://github.com/shear99) ([#3314](https://github.com/jesdga95/basalt/pull/3314), [#3315](https://github.com/jesdga95/basalt/pull/3315)) & [@boernerpascal](https://github.com/boernerpascal) ([#3172](https://github.com/jesdga95/basalt/pull/3172)) *(merged upstream in `v0.10.0+`)*
- **v2 Archived Experiments:** [@cxfcxf](https://github.com/cxfcxf) (PR [#3303](https://github.com/jesdga95/basalt/pull/3303)) · [@KurrynDev13](https://github.com/KurrynDev13) ([`Basalt-Ada#81`](https://github.com/KurrynDev13/Basalt-Ada/pull/81))
- **Comparison Engines Tested / Audited:** Valeriy Selitskiy ([@WaveCut](https://x.com/WaveCut) · [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)), Georgi Gerganov ([@ggerganov](https://x.com/ggerganov) · [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)), [`V3sr/chonk.cpp`](https://github.com/V3sr/chonk.cpp), [`Brontir/NInferno`](https://github.com/Brontir/NInferno), [`RubenTorney/Strata`](https://github.com/RubenTorney/Strata), [`mw00/project-maya`](https://github.com/mw00/project-maya)
- **24 GB Patches, Calibrated Profile & Benchmarks:** [batschu AI Lab](https://batschu.com) ([@ZWc2i569131](https://x.com/ZWc2i569131))
