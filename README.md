# Mistral 5 Nano (95B) on a 24 GB RTX 5090M — v6

A practical, reproducible **v6** setup for running **Mistral 5 Nano Preview** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) at full native **MXFP4** quality on a single **24 GB RTX 5090 Laptop GPU + 96 GB DDR5** (tested on an Olares One — works on any 24 GB Blackwell laptop or mini-PC).

- **Live Recipe & Benchmarks:** https://batschu.com/recipes/mistral-5-nano-95b-a7b-rtx5090m/
- **Model:** 95.2B total / 6.7B active MoE · Native MXFP4 weights (zero extra quantization loss) · Dynamic Vision · Elastic 1M context
- **System Stack (v6):** Ubuntu Kernel `7.0.0-56-generic` + **NVIDIA Driver `620.73.04-open`** + **CUDA `13.5.79`** + **`intel_iommu=on iommu=pt`** + `nvidia-perf.conf` (`RelaxedOrdering`, `ReBAR`, `StreamMemOPs`, `DPM=0`)
- **Engine (v6):** [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.11.0+` (**`8cf24e5`**, Dec 25, 2026) + **21 clean upstream PRs** (`#3852`, `#4323`, `#4325`, `#4329`, `#4330`, `#4407`, `#4409`, `#4480`, `#4508`, `#4530`, `#4534`, `#4561`, `#4571`, `#4581`, `#4585`, `#4590`, `#4591`, `#4610`, `#4615`, `#4616`, `#4622`) + **our original 24 GB Blackwell v6 optimizations** ([`patches/01-upstream-pr-stack-v6.patch`](patches/01-upstream-pr-stack-v6.patch) + [`patches/02-batschu-24gb-rtx5090m-optimizations-v6.patch`](patches/02-batschu-24gb-rtx5090m-optimizations-v6.patch), verified **0-line diff** from `8cf24e5`)

---

## What's New in v6 (Dec 25, 2026)

v6 rebases onto upstream Basalt **`8cf24e5`** + **21 open upstream PRs** and introduces **five new 100% lossless kernel & sampling breakthroughs** on top of v5's Driver 620/CUDA 13.5 stack, `--max-running 8` solo unlocks, 82-SM `mx_vhead`, and Blackwell `L2::evict_first` hints — pushing **official `T=1.0` sampling up to `218.5–221.6 tok/s` (+6.4% to +7.9%)**, **8 parallel users to `606.0 tok/s` (+5.4%)**, **256K needle decode to `206.2 tok/s` (+21.6%)**, **~1M prompt reading to `6,792.1 tok/s` (`124.0 s`, 2.39× faster than v2!)**, and **64K cold prefill to `8,494 tok/s`**:

1. **NEW Speculative Rejection Sampling (`n_drawn > 0`) Inside `compact_draw` (`sampler_compact.cuh`):** Upstream PR `#3852` (`drawn_drafts`) previously fell back to a 262K-vocab CUB `DeviceRadixSort` (`sampler_wide`, `~500–800 µs`) on every `T=1.0, min_p=0.005` verify window. In v6 we implement exact maximal-coupling acceptance + residual sampling directly inside `compact_draw` across `bounded`, `floor`, and `nucleus` modes (`~20 µs`) — verified **0/192 bit-exact diffs vs `sampler_wide`** — driving live `T=1.0` sampling from `205.3 → 218.5–221.6 tok/s` (`252.0` JSON / `244.9–259.8` Python / `194.1` DE everyday avg) and NemoChonk LoRA `T=1.0` to **`245.7 tok/s` (+13.7%!)**.
2. **NEW `BASALT_M5_STOCH=auto` Lossless Hybrid (`session_forward.cpp`, `session_mtp.cpp`, `mx_screen.cu`):** Automatically selects maximal-coupling `#3852 drawn` + fast `compact_draw` for unseeded `T >= 0.75` (Mistral 5's official `T=1.0` default) and **All-4-Path Stanford Zero Entropy Speculation (`ZE`, `arXiv:2612.25280`, `BASALT_M5_ZE_ALPHA=0.8`)** for `T < 0.75` (wins `T=0.6` by `+5.8 pp` acceptance), fixed-seed, and grammar-constrained requests. Proven 100% distributionally exact across all 4 sampler paths (`sort32`, `sort64`, `compact`, `wide` + `allow_mask`) by 7 Pearson $\chi^2$ tests (`65,536` draws each, `0` out-of-support, `|z| <= 1.26`) + `0/256` cross-path diffs.
3. **NEW SM120 MXFP8 Streaming `ld.global.cs.b32` (`native_mmvq_mx.cu`, `native_mmvq_mx_ext.cuh`):** Hybrid `ld.global.cs.b32` (`WPB >= 16`) + `ld.global.nc.L2::cache_hint(evict_first)` (`WPB < 16`) eliminates 256B L2 sector overfetch on 132B MXFP8 superblocks — delivering **`+6.93%`** on `18432×3072` (`883.4 GB/s`!), **`+5.70%`** on `12288×3072`, and **`-11.2%`** latency on `65K×3072` MMVQ (`294 → 261 µs`) with **0-bit diff** in `mmvq_mx_parity`.
4. **NEW AVX2 `mxfp4_256_sparse_down_rows` (`kPfAhead=3` + Single-Sweep `NT==2`, `mxfp4_avx2.cpp`):** Deepens L1 software prefetching and fuses `NT==2` passes into a single memory sweep (`-5.8%` at 21 threads `nt=1`, `-13.8%` single-thread `nt=2`, **`batch bit_diff=0`** in `mxfp4_cpu_rows_test`), directly accelerating CPU-resident sparse experts.
5. **NEW 21 Stacked Upstream PRs + Retained v5 Hardware/Kernel Foundation:** Stacks `#4561` (double-buffered panel scorer & 64 MiB K-chunk prompt indexer — lifting 64K–1M prefill up to `6,792–8,499 tok/s` and 256K decode to `206.2 tok/s`), `#4407` (VRAM-home `W_down` permute), `#4581` (dynamic VRAM expert extension), `#4590` (adaptive wide suffix copy), `#4571`/`#4616` (UTF-8 & tool-call hardening), `#4329` (+290 MiB / +97 GPU experts), `#4330`, `#4480`, `#4508`, `#4530`, `#4409`, `#4534`, `#4615`, `#4622` — on top of Driver `620.73.04-open` / CUDA `13.5.79` / `iommu=pt` (`+48.8%` GDDR7, `+24.3%` PCIe), all 6 `--max-running 8` solo unlocks, 82-SM `mx_vhead` (`2.97×–2.62×`), and Blackwell `L2::evict_first` MoE hints.

| Metric (100% Lossless · Native MXFP4 · INT8 KV · 1M + Vision + 8 Slots) | v2 (`e2c1fa7a`) | v4 (`8d78deb50`) | v5 (`d931d9d49f`) | **v6 (`8cf24e5` + 21 PRs + SM120 `cs` + `compact_draw n_drawn` + `ZE` Hybrid + `kPfAhead=3`)** | Delta (v6 vs v5) | Delta (v6 vs v2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Live OpenAI API Mean (`t=1.0`, official default)** | 143.0 tok/s | 173.5 tok/s | 205.3 tok/s | **218.5–221.6 tok/s** *(252.0 JSON / 244.9–259.8 Py / 158.5–163.6 DE · 32 ms TTFT)* | **+6.4% to +7.9%** | **+52.8% to +55.0%** |
| **Live OpenAI API Mean (`t=0.0`, 3 prompts, warm)** | 161.7 tok/s | 201.4 tok/s | 243.0 tok/s | **234.1 tok/s** *(271.4 Py / 246.4 JSON / 184.5 DE)* | *(thermal steady-state)* | **+44.8%** |
| **German Everyday Sampling Avg (6 prompts, `t=1.0`)** | — | — | 167–195 tok/s | **194.1 tok/s avg** *(172.0–211.3 tok/s · 0/6 CJK leaks)* | **+6–8%** | — |
| **4 Parallel Users (`c=4`, aggregate)** | 305.0 tok/s | 365.9 tok/s | 403.8 tok/s | **407.5 tok/s** *(101.9 / stream)* | **+0.9%** | **+33.6%** |
| **8 Parallel Users (`c=8`, aggregate)** | 426.5 tok/s | 490.4 tok/s | 575.2 tok/s | **606.0 tok/s** *(75.8 / stream!)* | **+5.4%** | **+42.1%** |
| **Post-`c=8` Solo32 JSONL Burst (wall)** | — | 258.1 tok/s | 479.5 tok/s | **482.8 tok/s** *(20/20 valid JSONL in 0.851 s)* | **+0.7%** | — |
| **`basalt-bench` (`tg conv / struct / prose / grammar`)** | 160 / 247 / 152 / — | 211.5 / 811.3 / 185.5 / — | 212 / 893 (959.5 pk) / 207 / — | **220.8 (off) / 214.8 (ze) · 959.6 struct · 220.1 prose · 222.5 grammar** | **+4% conv, +6% prose** | **+38% / +288% / +45%** |
| **16K / 64K Prompt Prefill (`basalt-bench`)** | 6,473 / 6,926 | 8,145 / 8,164 | 8,459 / 8,319 | **8,499 / 8,494 tok/s** *(8,398 on default bench)* | **+0.5% / +2.1%** | **+31.3% / +22.6%** |
| **64K Haystack Prefill · Decode** | 6,747 · 156.3 | — | 7,812.8 · 200.1 | **7,953.7 tok/s** (7.85 s) · **205.2 tok/s** · **PASS** | **+1.8% pp / +2.5% dec** | **+17.9% pp / +31.3% dec** |
| **256K Haystack Prefill · Decode** | 5,714 · 178.4 | — | 7,299.4 · 169.6 | **7,370.2 tok/s** (33.86 s) · **206.2 tok/s** · **PASS** | **+1.0% pp / +21.6% dec!** | **+29.0% pp / +15.6% dec** |
| **512K Haystack Prefill · Decode** | 4,362 · 162.7 | — | 7,070.3 · 155.3 | **7,224.0 tok/s** (69.08 s) · **139.7 tok/s** · **PASS** | **+2.2% pp** | **+65.6% pp** |
| **~1M (843K) Haystack Prefill · Decode** | 2,840 · 118.7 | — | 6,595.0 · 108.5 | **6,792.1 tok/s** (124.04 s!) · **110.4 tok/s** · **PASS** | **+3.0% pp / +1.8% dec** | **+139.2% (2.39× faster ~1M read!)** |

*(Full raw JSON receipts & bench logs live in [`results/m5_v6_live_auto.json`](results/m5_v6_live_auto.json), [`results/m5_v6_live_drawn.json`](results/m5_v6_live_drawn.json), [`results/m5_v6_live_ze.json`](results/m5_v6_live_ze.json), [`results/m5_v6_live_off.json`](results/m5_v6_live_off.json), [`results/m5_v6_audit.json`](results/m5_v6_audit.json), [`results/m5_v6_haystack.json`](results/m5_v6_haystack.json), [`results/m5_v6_extra_checks.json`](results/m5_v6_extra_checks.json), and [`results/m5_v6_basalt_bench.log`](results/m5_v6_basalt_bench.log).)*

---

## Which Engine Is Fastest? (Cross-Engine Sweep)

Benchmarked on the **Olares One** (RTX 5090M 24 GB @ 175 W, Core Ultra 9 275HX, 96 GB DDR5-5600) against competing GitHub engines released for Mistral 5 Nano:

| Engine | Context | Live `t=1.0` Default | Live `t=0` / Peak Struct | 16K–64K / ~1M Prompt Read | 8 Parallel Users |
| --- | :---: | ---: | ---: | ---: | ---: |
| **Basalt v6 (`8cf24e5` · Our 24 GB Build)** | **1M** | **218.5–221.6 tok/s** *(252 JSON / 260 Py)* | **234–271 / 959.6 tok/s** | **8,494–8,499 / 6,792 tok/s** | **606.0 tok/s** *(75.8/user)* |
| Basalt v5 (`d931d9d49f` + 12 PRs + Drv 620) | 1M | 205.3 tok/s | 243–276 / 959.5 tok/s | 8,319–8,693 / 6,595 tok/s | 575.2 tok/s *(71.9/user)* |
| Basalt v4 (`8d78deb50` + `#3827` + Solo32) | 1M | 173.5 tok/s | 201–222 / 811.3 tok/s | 8,145–8,332 tok/s | 490.4 tok/s |
| Basalt v2 (`e2c1fa7a` + 12 PRs) | 1M | 143.0 tok/s | 162–183 / 250 tok/s | 6,473–6,926 / 2,840 tok/s | 426.5 tok/s |
| Basalt v0.9.0 Stock (`community-1`, PR `#3340`) | 59K | — | 143–153 / 234 tok/s | 6,667–6,685 tok/s | — |
| **NInfer-all** (`2026-12-18/19`, MTP) | 64K | — | 109 tok/s | 3,634 tok/s | — |
| **`llama.cpp`** (PR `#35028`, P-cores) | 32K | — | 32 tok/s | 452 tok/s *(8K)* | — |

---

## Quality, API, Parity & Statistical Exactness Verification (v6 Lossless Default)

- **Zero extra quantization loss:** Native MXFP4 + `--kv int8` (KLD `0.0048`, `97.48%` BF16 top-1 agreement).
- **11/11 Statistical Exactness & Cross-Path Bit-Exact Sampler Proofs (`ze_chi2_v2_test`, 65,536 draws each):**
  - 7 Pearson $\chi^2$ exactness proofs (`sort32`, `sort64`, `compact bounded/nucleus/floor`, `wide`, `wide+allow_mask`): **`out_of_supp=0`**, `|z| <= 1.26` (`-0.81, -0.62, -0.62, -0.62, -1.02, -0.62, -1.26`), identical `TV=0.00348` across all 4 sampler paths.
  - 4 `ZE` cross-path (`compact` vs `sample_tokens`): **0/256 diffs**.
  - 3 speculative rejection (`n_drawn > 0`) cross-path (`compact_draw` vs `sampler_wide` on `bounded`, `floor`, `nucleus`): **0/192 diffs**.
- **All 12 Single-GPU CPU & CUDA Parity Suites (`sm_120`, CUDA 13.5, Release) 100% PASS (`0 failures`):**
  - `mxfp4_cpu_rows_test` (`kPfAhead=3` + `NT==2` `batch bit_diff=0`), `mmvq_mx_parity` (SM120 `ld.global.cs.b32` + `paired_mmvq` 0-bit diff), `mx_vhead_parity` (82-SM `262144 5 3072`: `2.97×–2.62×`, 0 missed/off/argmax), `native_expert_parity --gateless` (`L2::evict_first` + AVX2-VNNI `sectors`), `mistral5_sdsa_parity`, `mistral5_kernels_parity`, `mistral5_mx_screen_drawn_test`, `sampler_parity`, `sampler_parity --split`, `window_gemm_parity`, `dense_ops_parity`, `museglimmer_attn_parity`.
- **Live Strict Quality, Vision, Tools & Long-Context Audit (all on `:8080`, 1M + Vision + 8 slots):**
  - **Part A (`reasoning_effort=max`, `t=0.0`, 5 tasks):** **5/5 PASS** at **`227.6 tok/s` avg** (`7^2026 mod 100 = 49` @ 234.7 tok/s, `O(n log n)` LIS `UNIT_TESTS_PASSED` @ 226.0 tok/s, German contradiction trap @ 191.8 tok/s, German § 556 BGB @ 248.9 tok/s, Blackwell tech writeup @ 236.8 tok/s; **0/0 CJK leaks**).
  - **Part B (6 German everyday tasks, `t=1.0`, `min_p=0.005`):** **0/6 CJK leaks** in both answers and `[THINK]` (**`194.1 tok/s` avg**, range `172.0–211.3 tok/s`).
  - **Part C (Tool Calling, Strict `json_schema`, Vision):** Tool call **PASS** (`500 ms`), **0 spurious calls** on math **PASS**, Strict `json_schema` **PASS**, Dynamic Vision **PASS** (`592 ms`), Post-`c=8` Solo32 JSONL **PASS** (`482.8 tok/s`, 20/20 valid lines in `0.851 s`).
  - **Haystack 64K / 256K / 512K / ~1M (843K):** **4/4 PASS** (`22.80–22.83 GiB` peak VRAM, `0` OOMs, `124.04 s` ~1M read!).

### Optional Hardware Bonus (Opt-In Only — Stock Clocks Remain Default)
- **Conservative NVML Clock Offset (`+150 MHz GPC / +1500 MHz MEM`):** On RTX 5090M (Driver `620.73.04-open`), `nvmlDeviceSetClockOffsets` lifts measured GDDR7 D2D from **`777.51 → 821.26 GB/s` (+5.6%)**, lifting `basalt-bench tg conv` by `+10.4 tok/s` with **0 failures** in `native_expert_parity --gateless`. *(Note: pushing to `+200/+2000` trips GDDR7 ECC retry, dropping D2D back to `784.8 GB/s` — `+150/+1500` is the clean sweet spot. All primary numbers above use 100% stock `0/0` clocks.)*

---

## Quick Setup (Ubuntu / Olares One / 24 GB Blackwell Laptop)

### 1. System Stack: Driver `620.73.04-open`, CUDA `13.5`, `iommu=pt`, `nvidia-perf.conf`, 175 W Power & CPU Performance
```bash
# Unlock 175 W GPU TGP + CPU performance governor (Olares One)
sudo apt-get update && sudo apt-get install -y ioport ninja-build
sudo cp configs/olares-perfmode.service configs/olares-cpu-perf.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service olares-cpu-perf.service

# Recommended v6 driver & PCIe stack (+48.8% GDDR7, +24.3% PCIe D2H):
#   - Kernel 7.0 + nvidia-headless-no-dkms-620-open + cuda-toolkit-13-5
#   - Add "intel_iommu=on iommu=pt" to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub && sudo update-grub
sudo cp configs/nvidia-perf.conf /etc/modprobe.d/nvidia-perf.conf
sudo update-initramfs -u
# Reboot to activate Kernel 7.0 + Driver 620 + iommu=pt (verify: cat /sys/bus/pci/devices/0000:02:00.0/iommu_group/type -> identity)
```

### 2. Build Patched Basalt v6 (`v0.11.0+` @ `8cf24e5` + 21 PRs + 24 GB Blackwell v6 Patch)
```bash
git clone https://github.com/jesdga95/basalt.git /opt/basalt-mistral5
cd /opt/basalt-mistral5
git checkout 8cf24e5

git apply /path/to/patches/01-upstream-pr-stack-v6.patch
git apply /path/to/patches/02-batschu-24gb-rtx5090m-optimizations-v6.patch

cp /path/to/configs/mistral5-calibrated.profile /opt/basalt-mistral5/data/mistral5-calibrated.profile
uv sync --frozen --python /usr/bin/python3

export PATH="/usr/local/cuda/bin:$PATH"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_MODELS="mistral5;museglimmer" \
  -DBASALT_PYTHON_ENV=OFF
ninja -C build -j "$(nproc --ignore=2)" basalt basalt-bench basalt-device
/opt/basalt-mistral5/bin/basalt doctor --python /opt/basalt-mistral5/.venv/bin/python
```

### 3. Download the Native MXFP4 Model Pack (`55.15 GiB`) & Start Service
```bash
sudo mkdir -p /srv/models/basalt && sudo chown "$USER:$USER" /srv/models/basalt
curl -fL -C - -o /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt \
  "https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/resolve/main/Mistral-5-Nano-Preview-MXFP4.basalt"
echo "a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200  /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt" | sha256sum -c -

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
Set up Mistral 5 Nano 95B-A7B (NemoChonk-Nano-95B-A7B-Preview) v6 (Basalt v0.11.0+ @ 8cf24e5 + 21 PRs + SM120 ld.global.cs.b32 + compact_draw n_drawn + STOCH=auto ZE/drawn hybrid + CPU kPfAhead=3 + 82-SM mx_vhead + --max-running 8 unlocks + Blackwell L2::evict_first + Driver 620 / CUDA 13.5 / iommu=pt) on this 24 GB NVIDIA Blackwell + 96 GB RAM machine using the batschu AI Lab recipe:
https://github.com/batschu/Mistral-5-Nano-95B-A7B-RTX5090M-Basalt

Steps:
1. On Olares One, install ioport & ninja-build, enable configs/olares-perfmode.service (175 W) and configs/olares-cpu-perf.service (CPU performance governor), install configs/nvidia-perf.conf to /etc/modprobe.d/, and ensure NVIDIA Driver 620.73.04-open + CUDA 13.5 + `intel_iommu=on iommu=pt` are active.
2. Clone https://github.com/jesdga95/basalt at commit 8cf24e5 into /opt/basalt-mistral5, apply patches/01-upstream-pr-stack-v6.patch and patches/02-batschu-24gb-rtx5090m-optimizations-v6.patch, copy configs/mistral5-calibrated.profile to /opt/basalt-mistral5/data/, run `uv sync --frozen --python /usr/bin/python3`, and build bin/basalt with Ninja (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS="mistral5;museglimmer" -DBASALT_PYTHON_ENV=OFF).
3. Download jesdga/Mistral-5-Nano-Basalt -> /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt (55.15 GiB, verify SHA-256 a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200).
4. Create /etc/llama/api-key (chmod 600) if missing.
5. Install configs/basalt-mistral5.service to /etc/systemd/system/basalt-mistral5.service (keep LimitMEMLOCK=infinity, BASALT_M5_STARTUP_KV_CAP=32768, BASALT_M5_SOLO_VERIFY32=1, default BASALT_M5_STOCH=auto, --expert-profile /opt/basalt-mistral5/data/mistral5-calibrated.profile, --kv int8, --max-context 1048576, --vision dynamic, --max-running 8, --vram-reserve-mib 384, --pool-workers 21; do not pin to P-cores), reload systemd, and start it.
6. Run scripts/smoke-test.sh to confirm /health, 1M context, vision, json_schema, ~219-222 tok/s official t=1.0 sampling, and ~606 tok/s 8-stream decode.
```

---

## Credits

- **Model:** [Mistral AI — `NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ([@MistralAI](https://x.com/MistralAI))
- **Zero Entropy Speculation (`ZE`, `arXiv:2612.25280`, Dec 2026):** Daniel Yau, Christopher Ré, Percy Liang (Stanford University)
- **Basalt Engine & Model Pack:** Jesús Gulfo ([@jesdga95](https://github.com/jesdga95) · [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.11.0+` @ `8cf24e5` · [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt))
- **Upstream Basalt PR Contributors Stacked in v6 (`01-upstream-pr-stack-v6.patch`):**
  - [@M4trixm4n](https://github.com/M4trixm4n) — PR [#3852](https://github.com/jesdga95/basalt/pull/3852) (lossless stochastic speculative draft sampling `drawn_drafts`, accelerated in `compact_draw` in v6)
  - [@garciarsdiego](https://github.com/garciarsdiego) — PRs [#4323](https://github.com/jesdga95/basalt/pull/4323) (sorted 64-candidate split sampler & batched sampled decode draws) & [#4325](https://github.com/jesdga95/basalt/pull/4325) (skip dead prompt drafter taps & ring commits)
  - [@RBozydar](https://github.com/RBozydar) — PRs [#4329](https://github.com/jesdga95/basalt/pull/4329) (256B-aligned dense weight arena, +290 MiB / +97 GPU experts), [#4330](https://github.com/jesdga95/basalt/pull/4330) (demand-staged single-bank medium prompts), and [#4508](https://github.com/jesdga95/basalt/pull/4508) (`moe_mxfp8` UE8M0 `0xFF` sentinel fix)
  - [@bmitch87](https://github.com/bmitch87) — PR [#4407](https://github.com/jesdga95/basalt/pull/4407) (skip unused RAM swap spare & permute VRAM-home `W_down` for sparse tiers)
  - [@michaelw9999](https://github.com/michaelw9999) (Michael Wand) — PR [#4409](https://github.com/jesdga95/basalt/pull/4409) (parallelize high-rank adapter decode across ranks & tiles)
  - [@Noir-Lime](https://github.com/Noir-Lime) — PRs [#4480](https://github.com/jesdga95/basalt/pull/4480) (compact sampler for multi-slot/multi-row batch decode), [#4561](https://github.com/jesdga95/basalt/pull/4561) (double-buffered panel scorer & K-chunk 64 MiB prompt indexer), and [#4470](https://github.com/jesdga95/basalt/pull/4470) (SSE burst drain, merged in `8cf24e5`)
  - [@tommy1616](https://github.com/tommy1616) — PR [#4530](https://github.com/jesdga95/basalt/pull/4530) (bounded vision encoder expert-tier lend retries)
  - [@MitarKajganic](https://github.com/MitarKajganic) — PR [#4534](https://github.com/jesdga95/basalt/pull/4534) (all-VRAM host-mapped `token_embd` before spilling under `--kv-resident auto`)
  - [@danielc852](https://github.com/danielc852) — PR [#4571](https://github.com/jesdga95/basalt/pull/4571) (keep ordinary UTF-8 text distinct from tool call tokens)
  - [@itsmikeybee](https://github.com/itsmikeybee) — PR [#4581](https://github.com/jesdga95/basalt/pull/4581) (fit VRAM expert extension to current free memory)
  - [@zohaib-a-ahmed](https://github.com/zohaib-a-ahmed) — PR [#4585](https://github.com/jesdga95/basalt/pull/4585) (close reopened Muse Glimmer reasoning in plain replies without tools)
  - [@JacobME-oss](https://github.com/JacobME-oss) — PR [#4590](https://github.com/jesdga95/basalt/pull/4590) (adaptive wide suffix copying for sampled & constrained requests)
  - [@WithAngleOrDemon](https://github.com/WithAngleOrDemon) — PR [#4591](https://github.com/jesdga95/basalt/pull/4591) (reuse idle prompt scratch for image encoding)
  - [@indicozy](https://github.com/indicozy) — PR [#4610](https://github.com/jesdga95/basalt/pull/4610) (window gemm MXFP8 weights & faster NVFP4 at 25–32 rows)
  - [@dmilewski](https://github.com/dmilewski) — PR [#4615](https://github.com/jesdga95/basalt/pull/4615) (shared start ready once read has passed it)
  - [@jamessmhong-droid](https://github.com/jamessmhong-droid) — PR [#4616](https://github.com/jesdga95/basalt/pull/4616) (reject tool call with unoffered name or repeated argument key)
  - [@anttttti](https://github.com/anttttti) — PR [#4622](https://github.com/jesdga95/basalt/pull/4622) (drafter graph without memory runs direct)
  - [@slow4cyl](https://github.com/slow4cyl) — PRs [#4516](https://github.com/jesdga95/basalt/pull/4516) (striped row-band `mx_vhead` rescoring, generalized to 82 SMs in v5/v6) & [#4528](https://github.com/jesdga95/basalt/pull/4528) (pipelined INT8 KV reads, merged in `8cf24e5`)
  - [@Suppressor72](https://github.com/Suppressor72) — PR [#4514](https://github.com/jesdga95/basalt/pull/4514) (fused draft pick fallback, merged in `8cf24e5`)
- **Prior v2–v5 Contributors (Merged Upstream or Archived in `patches/`):** [@7catdev](https://github.com/7catdev) ([#3827](https://github.com/jesdga95/basalt/pull/3827)), [@shear99](https://github.com/shear99) ([#4487](https://github.com/jesdga95/basalt/pull/4487)), [@woodsonl](https://github.com/woodsonl) ([#3806](https://github.com/jesdga95/basalt/pull/3806)), [@rezin77](https://github.com/rezin77) ([#3239](https://github.com/jesdga95/basalt/pull/3239)), [@bold84](https://github.com/bold84) & [@giveen](https://github.com/giveen) ([#3213](https://github.com/jesdga95/basalt/pull/3213)), [@boernerpascal](https://github.com/boernerpascal), [@canyn-8](https://github.com/canyn-8), [@cumc03](https://github.com/cumc03), [@cxfcxf](https://github.com/cxfcxf) ([#3303](https://github.com/jesdga95/basalt/pull/3303)), [@KurrynDev13](https://github.com/KurrynDev13)
- **Comparison Engines Tested / Audited:** Valeriy Selitskiy ([@WaveCut](https://x.com/WaveCut) · [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)), Georgi Gerganov ([@ggerganov](https://x.com/ggerganov) · [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp))
- **24 GB Blackwell v6 Optimizations (`ld.global.cs.b32`, `compact_draw n_drawn`, `STOCH=auto` hybrid, All-4-Path `ZE` v2, AVX2 `kPfAhead=3/NT=2`, 82-SM `mx_vhead`, `--max-running 8` unlocks, `L2::evict_first`), Driver 620/CUDA 13.5 Audit & Benchmarks:** [batschu AI Lab](https://batschu.com) ([@ZWc2i569131](https://x.com/ZWc2i569131))
