# Mistral 5 Nano 95B-A7B (`NemoChonk-Nano-95B-A7B-Preview`) on RTX 5090M (24 GB) — Custom Basalt v0.9.0+ · Elastic 1M INT8 KV · 246 tok/s Struct · 423 tok/s 8-Stream

Production recipe and custom 24 GB optimization patches for running **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (Mistral 5 Nano Preview — 95.2B total / 6.7B active MoE, 512 experts, 3-token MTP, Pixtral vision, 1M context) on a single **24 GB NVIDIA RTX 5090 Laptop GPU + 96 GB DDR5** (tested on an Olares One — applies directly to 24 GB Blackwell laptops & compact 5090M workstations) at **native MXFP4/MXFP8 precision (zero extra quantization loss, >= FP4 strictly enforced)**.

- **Live Recipe Page:** https://batschu.com/recipes/mistral-5-nano-95b-a7b-rtx5090m/
- **Base Engine:** [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.9.0` (`f45edb5` / `72a72749`) + 7 upstream perf PRs (`#3078, #3099, #3143, #3172, #3206, #3207, #3208, #3213`) + **5 custom 24 GB RTX 5090M patches** (included in [`patches/`](patches/))
- **Model Pack (Native MXFP4 Experts + MXFP8/BF16 Dense + MTP + Pixtral Vision):** [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) — `Mistral-5-Nano-Preview-MXFP4.basalt` (`55.15 GiB`, SHA-256 `a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200`)
- **Quality Gate (vLLM BF16 Reference, `--kv int8`):** KLD **`0.004803 ± 0.000372`** (median `0.000347`), Top-1 **`97.48 ± 0.22%`**, PPL ratio **`1.00472`**, **0/6 German CJK leaks**, **11/11 Vision Gate PASS**, **0 spurious tool calls**.

---

## 3-Engine Shootout on Identical Metal (RTX 5090M 24 GB @ 175 W · Core Ultra 9 275HX · 96 GB DDR5-5600)

All three engines tested on-metal with native **MXFP4** weights and **INT8/Q8_0** KV cache (zero sub-FP4 compression):

| Engine (Native MXFP4, INT8 KV) | Context | No-Draft Decode | MTP-3 Decode | 16K Prefill | 64K Prefill | VRAM Expert Cache |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Basalt `v0.9.0+` Custom (Ours)** | **1M (Elastic)** | **110 tok/s** | **159 conv · 246 struct · 152 prose** (`220.4` wt.) | **6,907 tok/s** | **7,041 tok/s** | **17.4 GiB** (`512/512` MTP) |
| Basalt `v0.9.0` Stock (`community-1`) | 59K | 110 tok/s | 151 conv · 229 struct · 143 prose (`202.0` wt.) | 6,683 tok/s | 6,685 tok/s | 17.1 GiB (`348/512` MTP) |
| Basalt `v0.9.0` Stock (`--max-context 1M`) | 1M | 110 tok/s | 131 conv · 228 struct · 132 prose (`196.1` wt.) | 6,653 tok/s | 6,661 tok/s | 11.0 GiB (`225/512` MTP) |
| **NInfer-all `2026-12-18.20`** | 64K | 85.7 tok/s | 109.1 tok/s (`60.5%` accept) | 3,678–3,709 tok/s | 3,634 tok/s | 11.7–12.1 GiB (`4.58 GiB` static ws) |
| **`llama.cpp` master PR `#35028`** (`-ncmoe 24 -t 8`) | 32K | 32.2 tok/s | — | 447 (2K) / 452 (8K) | — | 4 MoE layers on GPU |

> **Why Custom Basalt wins by 1.46×–2.25× over NInfer-all and 5×–7.6× over `llama.cpp`:**
> - **NInfer-all** reserves a fixed `4.58 GiB` workspace, leaving only `11.9 GiB` for cached experts on a 24 GB card; its MTP-3 decode (`109.1 tok/s`) barely matches Basalt's *non-speculative* decode (`109.6 tok/s`).
> - **`llama.cpp`** offloads whole layers statically (`-ncmoe 24` puts 4 of 28 MoE layers on GPU = `32.2 tok/s`; `-ncmoe 28` = `19.7 tok/s`), whereas Basalt's dynamic per-expert VRAM cache achieves a **94.2% GPU hit rate** (`95.15%` per-layer) from only 38% VRAM residency!

---

## Our 5 Custom 24 GB Engineering Optimizations (Zero Quality Loss)

Every tweak below was A/B ablated with `--seed 1` (and 3-repetition `-r 3` mean ± stddev verification for the top 5 combos). All 5 patches live in [`patches/02-batschu-24gb-rtx5090m-optimizations.patch`](patches/02-batschu-24gb-rtx5090m-optimizations.patch):

1. **Fix 24 GB MTP Starvation (`BASALT_M5_MTP_WEIGHT=3.15`):**
   In `mistral5/session_forward.cpp`, the MTP drafter calls `moe(..., ring=false)`, so off-card MTP experts are **zeroed out** and never promoted (`experts.cpp` sets `learn_layers = g.n_moe`). Upstream `kLayerSlotWeights[28]=1.9f` fit ~500/512 MTP experts on a 32 GB RTX 5090, but starved 24 GB cards down to **348/512** (at 64K) and **225/512** (at 1M!). Bumping MTP weight to `3.15` pins **512/512 MTP experts** in VRAM, boosting `struct` acceptance from `75.8%` to **`84.9–86.5%`** and `struct` speed to **`246 ± 1 tok/s`**.
2. **Elastic 1M-Context Expert Pool + Auto-Reclaim (`BASALT_M5_STARTUP_KV_CAP=32768` + `kv_room_wanted`/`kv_room_take`):**
   Upstream `model.cpp` deducts all `6.5 GiB` of 1M KV cells from the VRAM expert tier at startup even though `kv_pool_` is VMM-elastic — crushing `conv` from `154 → 131 tok/s` (-15%) and doubling DDR5 traffic (`1.31 TB`). Reserving only `32,768` KV cells upfront restores the full **17.4 GiB expert tier (`193/512` experts/layer + `512/512` MTP)** for daily `<32K` work (**+21.6% conv / +15.3% prose vs stock 1M**), while still growing seamlessly to 1M via VMM lend! We also implemented the 4 scheduler hooks missing in `mistral5` (`kv_room_wanted`, `kv_room_take`, `kv_by_card`, `kv_unmapped_by_card`) so idle >32K conversations automatically park to RAM (`--conversation-cache-mib 16384`) after 15 s and hand **5.63 GiB** right back to GPU experts (**104% decode recovery: `148.9 tok/s` post-1M vs `143.1 tok/s` pre-1M!**).
3. **24 GB Fast Cache Admission (`BASALT_M5_ADMIT_USES=1`, `HALF_LIFE=128`, `ADMIT_MARGIN=1`):**
   At 38% VRAM residency (vs 55%+ on 32 GB), stock admission (`uses=2, half_life=256, margin=2`) reacts too slowly to topic shifts. Faster admission pushes cache hit rate from `93.1% → 94.2%` (`95.15%` per-layer), slashes DDR5 reads by ~77–101 GB with `0` drops, and lifts `conv` to **`159 ± 4 tok/s`** (`162.9` peak) and `prose` to **`152 ± 2 tok/s`** (`154.6` peak).
4. **Multi-Pass Long-Prompt Prefill (`BASALT_M5_PROMPT_PASS=4`):**
   Upstream PR `#3172` added block-by-block passes so off-card experts copy over PCIe once per pass instead of once per chunk — but `session_prompt.cpp` still capped each call at `kMaxChunk` (`16384`), forcing `pass=1` on 64K+ prompts! Unlocking full-prompt multi-pass (`4 × 16K` chunks per pass) pushes 64K prefill past **7,000 tok/s** (**`7,041 tok/s`**, +5.7% vs stock `6,660`).
5. **Arrow Lake 275HX CPU Governor + Worker Lock (`performance` + `--pool-workers 21`):**
   - Switching `scaling_governor` from `powersave` to `performance` raises measured DDR5 read bandwidth from **`75.1 → 81.8 GB/s` (+9%)**.
   - **Inverse of the Strata P-Core Trap:** On Strata, E-cores halve speed; on Basalt's dynamic work-stealing AVX-VNNI doorbell pool, P-core pinning (`taskset -c 0-7 --pool-workers 7`) starves DDR5 throughput down to **`43.2 GB/s` (`141 tok/s`)**, while `--pool-workers 21` locks **`72–74.6 GB/s`** and prevents Basalt's autotuner from sporadically picking 15 workers (`65.7 GB/s`).
   - **VRAM Reserve Stability:** Keep `--vram-reserve-mib 384` (tested `256 MiB` — sporadically fails `cublasCreate` on prompt-path init!).

### Ablation Progression (Exact Measured `basalt-bench --seed 1`, `--kv int8`)

| Stage / Configuration | Context | `tg conv` | `tg struct` | `tg prose` | Weighted | `pp16K` | `pp64K` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock Basalt `v0.9.0` (1M context) | 1M | 130.8 | 227.8 | 131.8 | 196.1 | 6,653 | 6,661 |
| Stock Basalt `v0.9.0` (`community-1`, cold) | 59K | 151.0 | 229.0 | 142.6 | 202.0 | 6,683 | 6,685 |
| + 7 Upstream PRs (`#3078`–`#3213`) | 64K | 150.4 | 242.9 | 144.1 | 210.4 | 6,734 | 6,948 |
| + MTP 512/512 + Elastic 1M + CPU `perf` | 1M | 153.7 | 248.7 | 153.7 | 219.5 | 6,907 | 7,041 |
| **+ Fast Admission (`hl=128`) + `-w 21` (`-r 3` mean)** | **1M** | **159 ± 4** (`162.9` pk) | **246 ± 1** (`246.7` pk) | **152 ± 2** (`154.6` pk) | **220.4** | **6,907** | **7,041** |
| *(Trap tested)* P-Core Pinning (`taskset -c 0-7 -w 7`) | 1M | 141.3 | 233.6 | 143.8 | 204.7 | — | — |

---

## Live OpenAI API, Multi-Stream, Long-Context, Vision & Quality Audits

Tested live against `basalt serve` on `:8080` (`--kv int8 --max-context 1048576 --vision dynamic --max-running 8 --vram-reserve-mib 384 --pool-workers 21`):

### 1. Live Streaming Throughput (Single & Parallel)

| Workload (`--max-context 1048576`) | Greedy (`t=0.0`) | Official (`t=1.0, min_p=0.005`) | Power / Temp / VRAM |
| --- | ---: | ---: | --- |
| **Python LRU + Pytest** | **183.7 tok/s** (441 ms TTFT) | **156.0 tok/s** (352 ms TTFT) | 144–172 W · 61–64 °C · 23.1–23.5 GiB |
| **German Tech Prose** | **151.0 tok/s** | **130.2 tok/s** | 143 W · 61–64 °C |
| **12-Item Structured JSON** | **151.3 tok/s** | **143.2 tok/s** | 144–146 W · 63–65 °C |
| **3-Prompt Mean** | **162.0 tok/s** | **143.1 tok/s** | — |
| **4 Parallel Streams (`c=4`)** | **294.7 tok/s agg** (`73.7` / stream) | — | 154 W · 66 °C · 23.5 GiB |
| **8 Parallel Streams (`c=8`)** | **423.4 tok/s agg** (`52.9` / stream) | — | 155 W · 68 °C · 23.5 GiB |

### 2. Long-Context Needle-in-a-Haystack & Post-1M Auto-Reclaim

| Prompt Tokens | TTFT | Prefill Speed | Live Decode | VRAM / RAM | Result |
| ---: | ---: | ---: | ---: | ---: | :---: |
| **60,939** (64K) | **9.01 s** | **6,766 tok/s** | **137.1 tok/s** | 22.7 / 57.1 GiB | **PASS** (`COPPER-FALCON-7491`) |
| **243,744** (256K) | **43.74 s** | **5,572 tok/s** | **145.3 tok/s** | 22.7 / 57.3 GiB | **PASS** (`OBSIDIAN-COMET-3824`) |
| **487,310** (512K) | **116.11 s** | **4,197 tok/s** | **124.9 tok/s** | 22.7 / 57.4 GiB | **PASS** (`GRANITE-VECTOR-9156`) |
| **932,981** (~1M) | 362.96 s | **2,571 tok/s** | **103.7 tok/s** | 22.7 / 62.7 GiB | *Caveat below (`max_tokens`)* |
| **Post-1M Reclaim** *(after 15 s grace)* | 314 ms | — | **148.9 tok/s** (`166.2` Py) | **5.63 GiB freed** | **PASS (104% recovery!)** |

### 3. Quality, German Hygiene, Vision & Honest Caveats

- **Official vLLM BF16 Reference Quality Suite (`--smoke`, 21 convs / 26,133 rows, 2,000 bootstrap resamples):**
  - **`--kv int8` (Recommended Default):** KLD **`0.004803 ± 0.000372`** (median `0.000347`), Top-1 **`97.48 ± 0.22%`**, PPL ratio **`1.00472`** (`1.2801` vs `1.2741`).
  - `--kv fp8`: KLD `0.005203 ± 0.000394`, Top-1 `97.26 ± 0.24%`, PPL ratio `1.00474` (same 528 B/token size — `int8` gives 7.7% lower KLD at zero speed cost!).
- **6-Prompt German Everyday Audit (`effort=low`, `t=1.0`, `min_p=0.005`):** **0/6 CJK leaks** in answers AND thinking (`127–146 tok/s`).
- **Vision Gate (`--vision dynamic`):** **11/11 ALL OK** (all 9 synthetic images + 2-image turn + multi-turn recall); text decode `188.0 tok/s` before → **`193.1 tok/s`** after (zero regression).
- **Tool Calling Audit:** Auto tool call **PASS** (`780 ms`), **0 spurious calls** on math **PASS**.
- **Honest Caveat — Verbose Thinking Budget at `high`/`max` & ~1M:**
  Mistral 5 Nano Preview always thinks inside `[THINK]...[/THINK]`. On our 5-task `effort=high` audit (`t=1.0, min_p=0.005, max_tokens=6144`), it passed **4/5** (`Math`, `O(n log n) Python LIS 4/4 unit tests`, `German 4×4 Contradiction Trap`, `German Blackwell Tech Writeup`, **0/0 CJK leaks**), while open-ended German legal essays (`Mietrecht § 556 BGB`) naturally used >6,144 tokens of thinking (not a quantization loop — `effort=low` answers cleanly in `616` tokens). Similarly, at 933K context, `max_tokens=512` was exhausted inside `[THINK]` before emitting the needle. **Tip:** Pass `max_tokens >= 12288` for `high`/`max` essays (or `max_tokens >= 1024` / `--reasoning-budget-tokens` for ~1M queries), and use `effort=low` for fast coding/summarization API calls.

---

## Setup Instructions

### 1. (Olares One only) Unlock 175 W GPU + CPU `performance` Governor
```bash
sudo apt-get update && sudo apt-get install -y ioport
sudo cp configs/olares-perfmode.service configs/olares-cpu-perf.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service olares-cpu-perf.service
```

### 2. Build Patched Basalt `v0.9.0+` (`sm_120`, CUDA 13+)
```bash
git clone https://github.com/jesdga95/basalt.git /opt/basalt-mistral5
cd /opt/basalt-mistral5
git checkout 72a72749   # v0.9.0

# Apply stacked upstream perf PRs + our 5 custom 24 GB patches (+ optional --before-load hook)
git apply /path/to/patches/01-upstream-pr-stack-3078-3099-3172-3206-3213.patch
git apply /path/to/patches/02-batschu-24gb-rtx5090m-optimizations.patch
git apply /path/to/patches/03-before-load-hook.patch   # optional, for GPU worker drain hook

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r serve/requirements.txt

export PATH="/usr/local/cuda/bin:$PATH"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_MODELS=mistral5 \
  -DBASALT_PYTHON_ENV=OFF
cmake --build build --target basalt basalt-bench -j "$(nproc --ignore=2)"
/opt/basalt-mistral5/bin/basalt doctor --python /opt/basalt-mistral5/.venv/bin/python
```

### 3. Download the Official Native MXFP4 `.basalt` Pack (`55.15 GiB`)
```bash
sudo mkdir -p /srv/models/basalt && sudo chown "$USER:$USER" /srv/models/basalt
curl -fL -C - -o /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt \
  "https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/resolve/main/Mistral-5-Nano-Preview-MXFP4.basalt"
echo "a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200  /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt" | sha256sum -c -
```

### 4. Generate API Key, Install Systemd Service & Smoke Test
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
Set up Mistral 5 Nano 95B-A7B (NemoChonk-Nano-95B-A7B-Preview, native MXFP4, Elastic 1M INT8 KV, MTP-512, Dynamic Vision) on this 24 GB NVIDIA Blackwell + 96 GB RAM machine (Olares One / RTX 5090M laptop running Ubuntu) using the batschu AI Lab recipe:
https://github.com/batschu/Mistral-5-Nano-95B-A7B-RTX5090M-Basalt

Steps:
1. If running on Olares One, install ioport and enable configs/olares-perfmode.service (175 W GPU TGP) and configs/olares-cpu-perf.service (CPU scaling_governor=performance -> 81.8 GB/s DDR5).
2. Clone https://github.com/jesdga95/basalt at v0.9.0 (72a72749) into /opt/basalt-mistral5, apply patches/01-upstream-pr-stack-3078-3099-3172-3206-3213.patch and patches/02-batschu-24gb-rtx5090m-optimizations.patch, create .venv, and build bin/basalt (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=mistral5 -DBASALT_PYTHON_ENV=OFF).
3. Download jesdga/Mistral-5-Nano-Basalt -> /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt (55.15 GiB, verify SHA-256 a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200).
4. Generate /etc/llama/api-key (chmod 600) if missing.
5. Install configs/basalt-mistral5.service to /etc/systemd/system/basalt-mistral5.service (preserve LimitMEMLOCK=infinity, the 6 BASALT_M5_* env vars, --kv int8, --max-context 1048576, --vision dynamic, --max-running 8, --vram-reserve-mib 384, --pool-workers 21, --conversation-cache-mib 16384 — do NOT pin to P-cores only!), reload systemd, and start the service.
6. Run scripts/smoke-test.sh to verify /health, n_ctx=1048576, image modality, and clean German/math output.
```

---

## Credits & Upstream Projects

- **Model:** [Mistral AI — `mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
- **Inference Engine & Official Pack:** [`jesdga95/basalt`](https://github.com/jesdga95/basalt) & [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt)
- **Comparison Engines Benchmarked:** [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all) & [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)
- **24 GB Engineering, Patches & Benchmarks:** [batschu AI Lab](https://batschu.com) ([@ZWc2i569131](https://x.com/ZWc2i569131))
