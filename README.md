# Mistral 5 Nano (95B) on a 24 GB RTX 5090M — v5

A practical, reproducible **v5** setup for running **Mistral 5 Nano Preview** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) at full native **MXFP4** quality on a single **24 GB RTX 5090 Laptop GPU + 96 GB DDR5** (tested on an Olares One — works on any 24 GB Blackwell laptop or mini-PC).

- **Live Recipe & Benchmarks:** https://batschu.com/recipes/mistral-5-nano-95b-a7b-rtx5090m/
- **Model:** 95.2B total / 6.7B active MoE · Native MXFP4 weights (zero extra quantization loss) · Dynamic Vision · Elastic 1M context
- **System Stack (v5):** Ubuntu Kernel `7.0.0-56-generic` + **NVIDIA Driver `620.73.04-open`** + **CUDA `13.5.79`** + **`intel_iommu=on iommu=pt`** + `nvidia-perf.conf` (`RelaxedOrdering`, `ReBAR`, `StreamMemOPs`, `DPM=0`)
- **Engine (v5):** [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.11.0+` (`d931d9d49f`) + **12 clean upstream PRs** (`#4487`, `#4329`, `#4330`, `#4516`, `#4480`, `#4470`, `#4508`, `#4514`, `#4530`, `#4409`, `#4534`, `#4528`) + **our original 24 GB Blackwell v5 optimizations** ([`patches/`](patches/), verified **0-line diff** from `d931d9d49f`)

---

## What's New in v5 (Dec 24, 2026)

Five lossless breakthroughs stack cleanly from hardware driver up through CUDA/AVX2 kernels — pushing **100% lossless native MXFP4** on a single 24 GB laptop GPU to **`243.0 tok/s` mean live API (`t=0.0`)**, **`275.8 tok/s` live Python**, **`205.3 tok/s` sampling (`t=1.0`)**, **`575.2 tok/s` across 8 parallel users**, **`959.5 tok/s` peak structured decode**, and **`6,595 tok/s` (~1M) prompt reading**:

1. **System/Driver/CUDA 13.5 Hardware Stack (+48.8% GDDR7, +24.3% PCIe):** Upgrading from Driver `595` + CUDA `13.1` to **Kernel `7.0.0-56` + NVIDIA `620.73.04-open` + CUDA `13.5.79` + `iommu=pt` (`identity`) + `nvidia-perf.conf`** lifted measured RTX 5090M GDDR7 D2D bandwidth from **`523.18 → 778.54 GB/s` (+48.8%)** and PCIe 4.0 x16 D2H from **`22.98 → 28.57 GB/s` (+24.3%)**. *(Hardware note: GB203M's 2 disabled SMs — 82/84 active — are laser-fused in silicon and enforced by Blackwell BootFSM / FSP ROM RoT / signed GSP-FMC; unlocking them via software is impossible.)*
2. **Unlocked All 6 Solo Fast Paths on `--max-running 8`:** Upstream gated six major fast paths behind `m_.slots() == 1`, leaving multi-slot servers slower on single-user turns. In v5 we safely unlock all six for lone active rounds while keeping multi-slot batching (`c=4`/`c=8`) isolated:
   - **`pack_paired_downs`** (chunking `native_mxfp8_paired_mmvq` in `<=32`-row chunks)
   - **`DecodeCopies`** (whole-layer RAM→VRAM background borrow with `cudaDeviceSynchronize()` in `release()`)
   - **`router_logits_3072`**, **PR `#4480` `try_sample_compact`**, **`idx_panels`** long-context prompt screening, and **`Solo32`** (`BASALT_M5_SOLO_VERIFY32=1`).
3. **Blackwell SM120 `L2::evict_first` Streaming Cache Hints (`+4/+6 tok/s`, 0-bit diff):** Mistral 5 Nano streams 400+ MiB of MXFP4 experts per token through the 64 MiB L2 cache. Marking one-shot `W_up` loads (`cp.async.cg.shared.global.L2::cache_hint` via `createpolicy.fractional.L2::evict_first.b64`) and sparse `W_down` loads (`ld.global.nc.L2::cache_hint`) keeps hot KV cache, norms, and router weights resident in L2 — verified `+4.0 tok/s` (`tg conv`) and `+6.0 tok/s` (`tg prose`) over 3-rep controlled A/B with **0 failures** in `native_expert_parity --gateless`.
4. **82-SM Generalized `mx_vhead` (`#4516`) + Arena Packing (`#4329`, `+97` GPU experts):** Generalized `#4516`'s striped row-band vocabulary rescoring from desktop `sm_count() == 170` down to `sm_count() >= 64` for our 82-SM RTX 5090M (`3.03×–2.65×` faster than `mmvq` for `T=1..8`, `339–391 us` vs `1,025–1,036 us`). Combined with `#4329` (+290 MiB reclaimed VRAM = **+97 extra GPU experts, `5,626` resident**), `#4330` demand-staged medium prompts, and `#4470` SSE burst coalescing.
5. **Empirically-Tuned AVX2 Host Defaults + Upstream `v0.11` Tier Policy:**
   - Implemented a **0-bit-diff AVX2 + AVX-VNNI `mxfp4_sectors` kernel** (`50.21 logical GB/s` CPU, `1,215 logical GB/s` GPU) plus zero-spill single-pass `row_dot_1pass<NT>`, then A/B tested all combinations on dual-channel DDR5-5600. Controlled A/B proved `sparse_down` (`18%` columns read once across `NT` tokens) beats `sectors` (`54.8%` read separately per token) by `+9.0` `conv` / `+46.3` `struct` on dual-channel DDR5, and `#4487` zero-copy `ram_mapped=1` hurts `-24.3 tok/s` over PCIe 4.0 x16 — so v5 defaults to **`sparse_down` + `ram_mapped=0`** (both kept opt-in via `BASALT_M5_SECTORS=1` / `BASALT_M5_RAM_MAPPED=1`) and restores upstream `v0.11`'s superior tier defaults (`ADMIT=2, HL=256, MARGIN=2, MTP=1.9`).

| Metric (100% Lossless · Native MXFP4 · INT8 KV · 1M + Vision + 8 Slots) | v2 (`e2c1fa7a`) | v3 (`4b20ddcfc`) | v4 (`8d78deb50`) | **v5 (`d931d9d49f` + 12 PRs + Driver 620/CU13.5 + v5 Unlocks + `L2::evict_first`)** | Delta (v5 vs v4) | Delta (v5 vs v2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Live OpenAI API Mean (`t=0.0`, 3 prompts)** | 161.7 tok/s | 169.7 tok/s | 201.4 tok/s | **243.0 tok/s** *(222.7 wall)* | **+20.7%** | **+50.3%** |
| **Live Python Coding (`t=0.0`, decode)** | 182.7 tok/s | 172.4 tok/s | 221.6 tok/s | **275.8 tok/s** *(248.9 wall)* | **+24.5%** | **+51.0%** |
| **Live Structured JSON (`t=0.0`, decode)** | 152.3 tok/s | 168.8 tok/s | 195.6 tok/s | **261.9 tok/s** *(240.8 wall)* | **+33.9%** | **+72.0%** |
| **Live German Technical Prose (`t=0.0`, decode)** | 149.9 tok/s | 167.9 tok/s | 187.0 tok/s | **191.3 tok/s** *(178.5 wall)* | **+2.3%** | **+27.6%** |
| **Live OpenAI API Mean (`t=1.0`, 3 prompts)** | 143.0 tok/s | 146.0 tok/s | 173.5 tok/s | **205.3 tok/s** *(229.9 Py / 222.0 JSON / 163.9 DE · 29–35 ms TTFT)* | **+18.3%** | **+43.6%** |
| **4 Parallel Users (`c=4`, aggregate)** | 305.0 tok/s | 300.0 tok/s | 365.9 tok/s | **403.8 tok/s** *(101.0 / stream)* | **+10.4%** | **+32.4%** |
| **8 Parallel Users (`c=8`, aggregate)** | 426.5 tok/s | 410.7 tok/s | 490.4 tok/s | **575.2 tok/s** *(71.9 / stream)* | **+17.3%** | **+34.9%** |
| **Post-`c=8` Solo32 JSONL Burst (wall)** | — | — | 258.1 tok/s | **479.5 tok/s** *(20/20 valid JSONL in 0.91 s)* | **+85.8%** | — |
| **`basalt-bench` (`tg conv / struct / prose`)** | 160 / 247 / 152 | 170 / 264 / 160 | 211.5 / 811.3 / 185.5 | **212±2 / 893±10 (peak 959.5) / 207±4** | **+10–18% struct, +11.6% prose** | **+32% / +262% / +36%** |
| **16K / 64K Prompt Prefill (`basalt-bench`)** | 6,473 / 6,926 | 6,799 / 7,028 | 8,145 / 8,164 | **8,459±208 (8,693 warm) / 8,319±27** | **+3.9% / +1.9%** | **+30.7% / +20.1%** |
| **64K Haystack Prefill · Decode** | 6,747 · 156.3 | — | — | **7,812.8 tok/s** (7.80 s) · **200.1 tok/s** · **PASS** | — | **+15.8% pp / +28.0% dec** |
| **256K Haystack Prefill · Decode** | 5,714 · 178.4 | — | — | **7,299.4 tok/s** (33.39 s) · **169.6 tok/s** · **PASS** | — | **+27.7% pp** |
| **512K Haystack Prefill · Decode** | 4,362 · 162.7 | — | — | **7,070.3 tok/s** (68.92 s) · **155.3 tok/s** · **PASS** | — | **+62.1% pp** |
| **~1M (885K) Haystack Prefill · Decode** | 2,840 · 118.7 | — | — | **6,595.0 tok/s** (134.25 s!) · **108.5 tok/s** · **PASS** | — | **+132.2% (2.32× faster 1M read!)** |

*(Full A/B ladders, hardware bandwidth receipts, and raw JSON benchmarks live in [`results/v5_bench_ab.txt`](results/v5_bench_ab.txt), [`results/v5_live_bench.json`](results/v5_live_bench.json), [`results/v5_audit_quality.json`](results/v5_audit_quality.json), [`results/v5_haystack.json`](results/v5_haystack.json), and [`results/v5_post_1m_reclaim.json`](results/v5_post_1m_reclaim.json).)*

---

## Which Engine Is Fastest? (Cross-Engine Sweep)

Benchmarked on the **Olares One** (RTX 5090M 24 GB @ 175 W, Core Ultra 9 275HX, 96 GB DDR5-5600) against competing GitHub engines released for Mistral 5 Nano:

| Engine | Context | Live Chat / Code (`t=0`) | Structured / Burst | 16K–64K Prompt Read | 8 Parallel Users |
| --- | :---: | ---: | ---: | ---: | ---: |
| **Basalt v5 (`v0.11+` · Our 24 GB Build)** | **1M** | **191–276 tok/s** *(243 mean)* | **480–960 tok/s** | **8,319–8,693 tok/s** *(6,595 @ ~1M!)* | **575.2 tok/s** *(71.9/user)* |
| Basalt v4 (`8d78deb50` + `#3827` + Solo32) | 1M | 187–222 tok/s *(201 mean)* | 258–811 tok/s | 8,145–8,332 tok/s | 490.4 tok/s |
| Basalt v3 (`4b20ddcfc` + `mx_vhead`) | 1M | 168–172 tok/s *(170 mean)* | 264 tok/s | 6,799–7,028 tok/s | 410.7 tok/s |
| Basalt v2 (`e2c1fa7a` + 12 PRs) | 1M | 150–183 tok/s *(162 mean)* | 247–250 tok/s | 6,473–6,926 tok/s | 426.5 tok/s |
| Basalt v0.9.0 Stock (`community-1`, PR `#3340`) | 59K | 143–153 tok/s | 229–234 tok/s | 6,667–6,685 tok/s | — |
| **NInfer-all** (`2026-12-18/19`, MTP) | 64K | 109 tok/s | 109 tok/s | 3,634 tok/s | — |
| **`llama.cpp`** (PR `#35028`, P-cores) | 32K | 32 tok/s | 32 tok/s | 452 tok/s *(8K)* | — |

---

## Quality, API & 16/16 Parity Verification (v5 Lossless Default)

- **Zero extra quantization loss:** Native MXFP4 + `--kv int8` (KLD `0.0048`, `97.48%` BF16 top-1 agreement).
- **All 16 Single-GPU CPU & CUDA Parity Suites (`sm_120`, CUDA 13.5, Release) 100% PASS (`0 failures`):**
  - `mxfp4_cpu_rows_test`, `mx8_dense_test`, `native_expert_parity --gateless` (incl. `L2::evict_first` + AVX2-VNNI `sectors` 0-bit diff), `mmvq_mx_parity` (incl. `paired_mmvq` 1..32 bitwise exact), `moe_mxfp8_test`, `mistral5_sdsa_parity`, `mistral5_kernels_parity`, `mx_vhead_parity` (masks & 82-SM `262144 3 3072`: **3.03×**, 0 missed/off/argmax), `mistral5_kv_ensure_test`, `mistral5_memory_plan_test`, `mistral5_pass_plan_test`, `mistral5_places_test`, `mistral5_residency_test`, `mistral5_experts_learn_test`, `mistral5_vision_test`, `sampler_parity --split`.
- **Live Strict Quality, Vision, Tools & Long-Context Audit (all on `:8080`, 1M + Vision + 8 slots):**
  - **Part A (`reasoning_effort=max`, `t=0.0`, 5 tasks):** **5/5 PASS** at **`229.8 tok/s` avg** (`7^2026 mod 100 = 49` @ 245.6 tok/s, `O(n log n)` LIS 4/4 unit tests @ 231.1 tok/s, German contradiction trap @ 203.9 tok/s, German § 556 BGB @ 249.1 tok/s, Blackwell tech writeup @ 219.4 tok/s; **0/0 CJK leaks**).
  - **Part B (6 German everyday tasks, `t=1.0`, `min_p=0.005`):** **0/6 CJK leaks** in both answers and `[THINK]` (`167–195 tok/s`).
  - **Part C (Tool Calling, Strict `json_schema`, Vision):** Tool call **PASS** (`530 ms`), **0 spurious calls** on math **PASS**, Strict `json_schema` **PASS** (`502 ms`), Dynamic Vision **PASS** (`613 ms`), Post-`c=8` Solo32 JSONL **PASS** (`479.5 tok/s`, 20/20 valid lines).
  - **Haystack 64K / 256K / 512K / ~1M (885K):** **4/4 PASS** (`22.74–22.80 GiB` peak VRAM, `0` OOMs) + immediate post-1M VRAM reclaim verified.

### Optional Hardware Bonus (Opt-In Only — Stock Clocks Remain Default)
- **Conservative NVML Clock Offset (`+150 MHz GPC / +1500 MHz MEM`):** On RTX 5090M (Driver `620.73.04-open`), `nvmlDeviceSetClockOffsets` lifts measured GDDR7 D2D from **`777.51 → 821.26 GB/s` (+5.6%)**, lifting `basalt-bench tg conv` from **`212 → 222.4 tok/s` (+10.4 tok/s)** with **0 failures** in `native_expert_parity --gateless`. *(Note: pushing to `+200/+2000` trips GDDR7 ECC retry, dropping D2D back to `784.8 GB/s` — `+150/+1500` is the clean sweet spot. All primary numbers above use 100% stock `0/0` clocks.)*

---

## Quick Setup (Ubuntu / Olares One / 24 GB Blackwell Laptop)

### 1. System Stack: Driver `620.73.04-open`, CUDA `13.5`, `iommu=pt`, `nvidia-perf.conf`, 175 W Power & CPU Performance
```bash
# Unlock 175 W GPU TGP + CPU performance governor (Olares One)
sudo apt-get update && sudo apt-get install -y ioport ninja-build
sudo cp configs/olares-perfmode.service configs/olares-cpu-perf.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service olares-cpu-perf.service

# Recommended v5 driver & PCIe stack (+48.8% GDDR7, +24.3% PCIe D2H):
#   - Kernel 7.0 + nvidia-headless-no-dkms-620-open + cuda-toolkit-13-5
#   - Add "intel_iommu=on iommu=pt" to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub && sudo update-grub
sudo cp configs/nvidia-perf.conf /etc/modprobe.d/nvidia-perf.conf
sudo update-initramfs -u
# Reboot to activate Kernel 7.0 + Driver 620 + iommu=pt (verify: cat /sys/bus/pci/devices/0000:02:00.0/iommu_group/type -> identity)
```

### 2. Build Patched Basalt v5 (`v0.11.0+` @ `d931d9d49f` + 12 PRs + 24 GB Blackwell v5 Patch)
```bash
git clone https://github.com/jesdga95/basalt.git /opt/basalt-mistral5
cd /opt/basalt-mistral5
git checkout d931d9d49f

git apply /path/to/patches/01-upstream-pr-stack-v5.patch
git apply /path/to/patches/02-batschu-24gb-rtx5090m-optimizations-v5.patch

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
Set up Mistral 5 Nano 95B-A7B (NemoChonk-Nano-95B-A7B-Preview) v5 (Basalt v0.11.0+ @ d931d9d49f + 12 PRs + 82-SM mx_vhead + --max-running 8 unlocks + Blackwell L2::evict_first + Driver 620 / CUDA 13.5 / iommu=pt) on this 24 GB NVIDIA Blackwell + 96 GB RAM machine using the batschu AI Lab recipe:
https://github.com/batschu/Mistral-5-Nano-95B-A7B-RTX5090M-Basalt

Steps:
1. On Olares One, install ioport & ninja-build, enable configs/olares-perfmode.service (175 W GPU) and configs/olares-cpu-perf.service (CPU performance governor), install configs/nvidia-perf.conf to /etc/modprobe.d/, and ensure NVIDIA Driver 620.73.04-open + CUDA 13.5 + `intel_iommu=on iommu=pt` are active.
2. Clone https://github.com/jesdga95/basalt at commit d931d9d49f into /opt/basalt-mistral5, apply patches/01-upstream-pr-stack-v5.patch and patches/02-batschu-24gb-rtx5090m-optimizations-v5.patch, copy configs/mistral5-calibrated.profile to /opt/basalt-mistral5/data/, run `uv sync --frozen --python /usr/bin/python3`, and build bin/basalt with Ninja (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS="mistral5;museglimmer" -DBASALT_PYTHON_ENV=OFF).
3. Download jesdga/Mistral-5-Nano-Basalt -> /srv/models/basalt/Mistral-5-Nano-Preview-MXFP4.basalt (55.15 GiB, verify SHA-256 a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200).
4. Create /etc/llama/api-key (chmod 600) if missing.
5. Install configs/basalt-mistral5.service to /etc/systemd/system/basalt-mistral5.service (keep LimitMEMLOCK=infinity, BASALT_M5_STARTUP_KV_CAP=32768, BASALT_M5_SOLO_VERIFY32=1, upstream v0.11 tier defaults, --expert-profile /opt/basalt-mistral5/data/mistral5-calibrated.profile, --kv int8, --max-context 1048576, --vision dynamic, --max-running 8, --vram-reserve-mib 384, --pool-workers 21; do not pin to P-cores), reload systemd, and start it.
6. Run scripts/smoke-test.sh to confirm /health, 1M context, vision, json_schema, and ~240–275 tok/s live decode.
```

---

## Credits

- **Model:** [Mistral AI — `NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) ([@MistralAI](https://x.com/MistralAI))
- **Basalt Engine & Model Pack:** Jesús Gulfo ([@jesdga95](https://github.com/jesdga95) · [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.11.0+` @ `d931d9d49f` · [`jesdga/Mistral-5-Nano-Basalt`](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt))
- **Upstream Basalt PR Contributors Stacked in v5 (`01-upstream-pr-stack-v5.patch`):**
  - [@shear99](https://github.com/shear99) — PR [#4487](https://github.com/jesdga95/basalt/pull/4487) (GPU compute of RAM-mapped experts — exposed opt-in via `BASALT_M5_RAM_MAPPED=1`)
  - [@RBozydar](https://github.com/RBozydar) — PRs [#4329](https://github.com/jesdga95/basalt/pull/4329) (256B-aligned dense weight arena, +290 MiB / +97 GPU experts), [#4330](https://github.com/jesdga95/basalt/pull/4330) (demand-staged single-bank medium prompts), and [#4508](https://github.com/jesdga95/basalt/pull/4508) (`moe_mxfp8` UE8M0 `0xFF` sentinel fix)
  - [@slow4cyl](https://github.com/slow4cyl) — PRs [#4516](https://github.com/jesdga95/basalt/pull/4516) (striped row-band `mx_vhead` rescoring, generalized to 82 SMs in v5) & [#4528](https://github.com/jesdga95/basalt/pull/4528) (pipelined INT8 KV reads)
  - [@Noir-Lime](https://github.com/Noir-Lime) — PRs [#4480](https://github.com/jesdga95/basalt/pull/4480) (compact sampler for multi-slot/multi-row batch decode) & [#4470](https://github.com/jesdga95/basalt/pull/4470) (SSE burst token drain & coalescing)
  - [@Suppressor72](https://github.com/Suppressor72) — PR [#4514](https://github.com/jesdga95/basalt/pull/4514) (fused draft pick fallback)
  - [@tommy1616](https://github.com/tommy1616) — PR [#4530](https://github.com/jesdga95/basalt/pull/4530) (bounded vision encoder expert-tier lend retries)
  - [@michaelw9999](https://github.com/michaelw9999) (Michael Wand) — PR [#4409](https://github.com/jesdga95/basalt/pull/4409) (high-rank adapter decode parallelization), plus earlier VMM reclaim PRs merged upstream
  - [@MitarKajganic](https://github.com/MitarKajganic) — PR [#4534](https://github.com/jesdga95/basalt/pull/4534) (all-VRAM host-mapped `token_embd` before spilling under `--kv-resident auto`)
- **Prior v2/v3/v4 Contributors (Merged Upstream or Archived in `patches/`):** [@7catdev](https://github.com/7catdev) ([#3827](https://github.com/jesdga95/basalt/pull/3827)), [@M4trixm4n](https://github.com/M4trixm4n) ([#3508](https://github.com/jesdga95/basalt/pull/3508)), [@woodsonl](https://github.com/woodsonl) ([#3806](https://github.com/jesdga95/basalt/pull/3806)), [@rezin77](https://github.com/rezin77) ([#3239](https://github.com/jesdga95/basalt/pull/3239)), [@bold84](https://github.com/bold84) & [@giveen](https://github.com/giveen) ([#3213](https://github.com/jesdga95/basalt/pull/3213)), [@boernerpascal](https://github.com/boernerpascal), [@canyn-8](https://github.com/canyn-8), [@cumc03](https://github.com/cumc03), [@cxfcxf](https://github.com/cxfcxf) ([#3303](https://github.com/jesdga95/basalt/pull/3303)), [@KurrynDev13](https://github.com/KurrynDev13)
- **Comparison Engines Tested / Audited:** Valeriy Selitskiy ([@WaveCut](https://x.com/WaveCut) · [`iamwavecut/ninfer-all`](https://github.com/iamwavecut/ninfer-all)), Georgi Gerganov ([@ggerganov](https://x.com/ggerganov) · [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp))
- **24 GB Blackwell v5 Unlocks (`--max-running 8` fast paths, 82-SM `mx_vhead`, Blackwell `L2::evict_first`, AVX2-VNNI `sectors`, zero-spill `row_dot_1pass`), Driver 620/CUDA 13.5 Audit & Benchmarks:** [batschu AI Lab](https://batschu.com) ([@ZWc2i569131](https://x.com/ZWc2i569131))
