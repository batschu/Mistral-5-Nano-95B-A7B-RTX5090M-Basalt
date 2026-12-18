# Mistral 5 Nano (95B) on a 24 GB RTX 5090M

A practical, reproducible setup for running **Mistral 5 Nano Preview** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) at full native **MXFP4** quality on a single **24 GB RTX 5090 Laptop GPU + 96 GB DDR5** (tested on an Olares One — works on any 24 GB Blackwell laptop or mini-PC).

- **Live Recipe & Benchmarks:** https://batschu.com/recipes/mistral-5-nano-95b-a7b-rtx5090m/
- **Model:** 95.2B total / 6.7B active MoE · Native MXFP4 weights (no extra quantization loss) · Vision · 1M context
- **Engine:** [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.9.0` + 7 upstream performance PRs + **5 custom 24 GB fixes** ([`patches/`](patches/))

---

## Why This Setup Matters

A 95B model (~55 GB on disk) does not fit inside 24 GB of VRAM. Most engines either crawl on the CPU or force aggressive 2-bit/3-bit compression that hurts quality.

With **Basalt** and **five targeted 24 GB fixes** we engineered, Mistral 5 Nano runs at **full native FP4 precision** — matching the BF16 reference (`97.48%` top-1 agreement, `0.0048` KLD) — while feeling as fast as a much smaller GPU-only model:

- **159–246 tok/s** single-stream decode (184 tok/s on live Python coding)
- **423 tok/s** across 8 parallel streams at 155 W
- **7,041 tok/s** prompt reading (64K prompt in ~9 seconds)
- **1M context window** ready at all times — with automatic VRAM recovery after big prompts
- **Vision & Tool Calling** both working out of the box (`11/11` vision checks passed, zero spurious tool calls)

---

## Which Engine Is Fastest? (3-Engine Comparison)

We benchmarked all three engines that support Mistral 5 Nano on the **exact same machine** (Olares One, RTX 5090M 24 GB @ 175 W, Core Ultra 9 275HX, 96 GB DDR5-5600), all using native MXFP4 weights and INT8 KV cache:

| Engine | Context | Chat / Prose | Structured / Code | 64K Prompt Read | Notes |
| --- | :---: | ---: | ---: | ---: | --- |
| **Basalt `v0.9.0+` (Our 24 GB Build)** | **1M** | **152–159 tok/s** | **246 tok/s** | **7,041 tok/s** | **Winner** — full 1M context, no speed penalty |
| Basalt `v0.9.0` Stock (`community-1`) | 59K | 143–151 tok/s | 229 tok/s | 6,685 tok/s | Leaves ~164 drafter experts off-GPU |
| Basalt `v0.9.0` Stock (`--max-context 1M`) | 1M | 131–132 tok/s | 228 tok/s | 6,661 tok/s | Loses 6.5 GB of expert cache upfront |
| **NInfer-all** (`2026-12-18`, MTP-3) | 64K | 109 tok/s | 109 tok/s | 3,634 tok/s | Fixed 4.6 GB workspace limits GPU cache |
| **`llama.cpp`** (PR `#35028`, P-cores) | 32K | 32 tok/s | 32 tok/s | 452 tok/s *(8K)* | Static layer offload (only 4 MoE layers fit) |

**Takeaway:** Our patched Basalt build is **1.5–2.25× faster than NInfer-all** and **5–7.6× faster than `llama.cpp`** on decode, and nearly **2× faster on prompt reading** than NInfer-all.

---

## What We Fixed for 24 GB GPUs

Basalt `v0.9.0` was tuned around 32 GB desktop RTX 5090 cards. On a 24 GB laptop GPU, five bottlenecks showed up immediately — so we fixed all five cleanly in [`patches/02-batschu-24gb-rtx5090m-optimizations.patch`](patches/02-batschu-24gb-rtx5090m-optimizations.patch):

1. **Keep the entire MTP drafter on the GPU (`512 / 512` experts)**
   Mistral 5 Nano uses a built-in 3-token drafter (MTP). On 24 GB, stock Basalt evicted 164–287 drafter experts off the card (zeroing them out and lowering draft acceptance). Raising the drafter's VRAM weight keeps all **512/512 MTP experts** on the GPU, jumping structured output acceptance from `75.8%` to **`85–86.5%`** (`246 tok/s`).

2. **Elastic 1M context without slowing down normal chats**
   Stock Basalt reserves 6.5 GB of VRAM upfront for a 1M context window even when you send a 50-token message — cutting chat speed by 15%. Our patch reserves only 32K upfront (keeping **17.4 GB** free for active experts, **+21.6%** faster chats) and borrows VRAM on demand when a long prompt arrives.

3. **Automatic VRAM recovery after huge prompts**
   We noticed `mistral5` was missing Basalt's scheduler hooks to move idle long conversations from VRAM to RAM. Adding those hooks (`kv_room_wanted` / `kv_room_take`) automatically frees **5.6 GB of VRAM** 15 seconds after a ~1M request finishes — restoring full speed (`148.9 tok/s` mean, `166.2 tok/s` Python) with zero restart.

4. **Faster cache adaptation + multi-pass long prompt reading**
   Tuning cache admission for 24 GB residency raises the GPU expert hit rate to **94.2%** (`95.15%` per-layer) even though only 38% of experts fit in VRAM at once. Unlocking multi-pass prefill across 64K prompts copies off-card experts over PCIe **once instead of four times**, pushing 64K prompt reading past **7,000 tok/s**.

5. **CPU governor + worker lock (and a surprise about P-cores)**
   Switching the Intel Core Ultra 9 275HX to the `performance` governor boosts DDR5 memory bandwidth from **75.1 → 81.8 GB/s (+9%)**, and locking `--pool-workers 21` keeps CPU expert compute steady at `72–74 GB/s`.

---

## Real-World Performance & Quality

All tests below ran live against the production OpenAI API (`:8080`, 1M context, INT8 KV, Dynamic Vision):

### Speed

| Workload | Speed | Power / Temp |
| --- | ---: | --- |
| Live Python coding (`t=0` / `t=1.0`) | **183.7 / 156.0 tok/s** | 144–172 W · 61–64 °C |
| 3-Prompt average (Python, German, JSON) | **162.0 / 143.1 tok/s** | 143–146 W · 63 °C |
| 4 parallel users (`c=4`) | **294.7 tok/s** *(74 / stream)* | 154 W · 66 °C |
| 8 parallel users (`c=8`) | **423.4 tok/s** *(53 / stream)* | 155 W · 68 °C |
| 64K document + needle recall | **6,766 tok/s** read · **137 tok/s** decode | **PASS** (9 s wait) |
| 256K document + needle recall | **5,572 tok/s** read · **145 tok/s** decode | **PASS** (44 s wait) |
| 512K document + needle recall | **4,197 tok/s** read · **125 tok/s** decode | **PASS** (116 s wait) |
| ~1M document (933K tokens) | **2,571 tok/s** read · **104 tok/s** decode | 22.7 GB VRAM · 63 GB RAM |

### Quality Checks

- **Zero extra quantization loss:** Against the official vLLM BF16 reference (`--kv int8`), KLD is **`0.0048`** with **`97.48%` top-1 token agreement** and `1.0047` perplexity ratio. (`--kv int8` beats `--kv fp8` at the exact same memory footprint.)
- **Clean German output:** **0/6** stray Chinese/CJK characters across both answers and thinking blocks on everyday German tasks (`127–146 tok/s`).
- **Vision:** **11/11** checks passed (shapes, OCR, charts, multi-image order, multi-turn recall) with zero decode slowdown afterward (`188 → 193 tok/s`).
- **Tool Calling:** Clean function calling (`780 ms`) and **0 spurious tool calls** on normal math/chat prompts.

---

## Good to Know (Honest Caveats)

- **Do NOT pin Basalt to P-cores only:** If you used our earlier Strata recipe, you might remember `taskset -c 0-7` was mandatory there. For Basalt, the exact opposite is true — pinning to 7 P-cores drops DDR5 throughput to `43 GB/s` (`141 tok/s`). Use `--pool-workers 21` across all cores instead.
- **Give it headroom to think:** Mistral 5 Nano Preview always thinks inside `[THINK]...[/THINK]` before answering. For fast chat/coding APIs, pass `reasoning_effort: "low"`. For deep `high`/`max` essays or ~1M document queries, set `max_tokens` high enough (`>= 1024` for 1M lookup, `>= 12288` for long German legal/technical essays) or set `reasoning_budget_tokens`.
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

### 2. Build patched Basalt `v0.9.0+`
```bash
git clone https://github.com/jesdga95/basalt.git /opt/basalt-mistral5
cd /opt/basalt-mistral5
git checkout 72a72749

git apply /path/to/patches/01-upstream-pr-stack-3078-3099-3172-3206-3213.patch
git apply /path/to/patches/02-batschu-24gb-rtx5090m-optimizations.patch
git apply /path/to/patches/03-before-load-hook.patch   # optional: GPU worker drain hook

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
Set up Mistral 5 Nano 95B-A7B (NemoChonk-Nano-95B-A7B-Preview) on this 24 GB NVIDIA Blackwell + 96 GB RAM machine using the batschu AI Lab recipe:
https://github.com/batschu/Mistral-5-Nano-95B-A7B-RTX5090M-Basalt

Steps:
1. On Olares One, install ioport and enable configs/olares-perfmode.service (175 W GPU) and configs/olares-cpu-perf.service (CPU performance governor).
2. Clone https://github.com/jesdga95/basalt at commit 72a72749 into /opt/basalt-mistral5, apply patches/01-upstream-pr-stack-3078-3099-3172-3206-3213.patch and patches/02-batschu-24gb-rtx5090m-optimizations.patch, create .venv, and build bin/basalt (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=mistral5 -DBASALT_PYTHON_ENV=OFF).
3. Download jesdga/Mistral-5-Nano-Basalt -> /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt (55.15 GiB, verify SHA-256 a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200).
4. Create /etc/llama/api-key (chmod 600) if missing.
5. Install configs/basalt-mistral5.service to /etc/systemd/system/basalt-mistral5.service (keep LimitMEMLOCK=infinity, the BASALT_M5_* env vars, --kv int8, --max-context 1048576, --vision dynamic, --max-running 8, --vram-reserve-mib 384, --pool-workers 21; do not pin to P-cores), reload systemd, and start it.
6. Run scripts/smoke-test.sh to confirm /health, 1M context, vision, and clean responses.
```

---

## Credits

- **Model:** [Mistral AI — `NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ([@MistralAI](https://x.com/MistralAI))
- **Basalt Engine & Model Pack:** Jesús Gulfo ([@jesdga95](https://github.com/jesdga95) · [`jesdga95/basalt`](https://github.com/jesdga95/basalt) · [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt))
- **Upstream Basalt PRs Stacked in `patches/01-...`:**
  - [@Noir-Lime](https://github.com/Noir-Lime) (James Zhao) — PRs [#3078](https://github.com/jesdga95/basalt/pull/3078), [#3099](https://github.com/jesdga95/basalt/pull/3099), [#3143](https://github.com/jesdga95/basalt/pull/3143)
  - [@boernerpascal](https://github.com/boernerpascal) (Pascal Börner) — PR [#3172](https://github.com/jesdga95/basalt/pull/3172)
  - [@rezin77](https://github.com/rezin77) — PR [#3206](https://github.com/jesdga95/basalt/pull/3206)
  - [@giveen](https://github.com/giveen) — PRs [#3207](https://github.com/jesdga95/basalt/pull/3207), [#3208](https://github.com/jesdga95/basalt/pull/3208)
  - [@bold84](https://github.com/bold84) (Benjamin Oldenburg) — PR [#3213](https://github.com/jesdga95/basalt/pull/3213)
- **Comparison Engines Tested:** Valeriy Selitskiy ([@WaveCut](https://x.com/WaveCut) · [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)) & Georgi Gerganov ([@ggerganov](https://x.com/ggerganov) · [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp))
- **24 GB Patches & Benchmarks:** [batschu AI Lab](https://batschu.com) ([@ZWc2i569131](https://x.com/ZWc2i569131))
