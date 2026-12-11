# Qwen4-35B-A3B on an 85W AMD Ryzen AI Max+ 395 (Strix Halo) Laptop — 101.9 to 143.1 tok/s (4-bit, 512K Context)

> **Single-stream, full 4-bit (`UD-Q4_K_XL` → `I4R128`), 512K context window, lossless speculative decoding (`On-Policy DFlash2`) — measured live on an 85W sustained TDP laptop.**
>
> 在 **85W 持续功耗墙的 AMD Ryzen AI Max+ 395（Strix Halo）笔记本** 上，保持完整 4-bit 精度 + **512K 超长上下文**，单流实测达到 **101.9 tok/s（中文问答·开思考）** 与 **143.1 tok/s（代码生成）**，较初始 Strata 基线（58.2 tok/s）提速 **+75% ~ +146%**。

---

## Hardware & Environment

| Spec | Value |
|---|---|
| **APU / GPU** | AMD Ryzen AI Max+ 395 ("Strix Halo") · Radeon 8060S (`gfx1151`, 40 CUs) |
| **Memory** | 128 GB LPDDR5X Unified Memory (~124 GiB usable, ~256 GB/s bandwidth) |
| **Power Limit** | **Laptop ~77–85 W sustained** (measured via `hwmon/power1_average`, non-adjustable BIOS wall) |
| **OS / ROCm** | Linux x86_64 · ROCm 10.1 (`/opt/rocm/core-10.1`) · Native build (no Docker) |
| **Model** | `Qwen4-35B-A3B` (4-bit `UD-Q4_K_XL` repacked to `I4R128`, 30 GB, `cosine_sim=0.995429`) |
| **Drafter** | `shunmoridev/Qwen4-35B-A3B-DFlash2-OnPolicy-Distill` quantized to `Q4_K_M` (230 MB) |
| **Context** | `524,288` (512K) · 2 GPU sessions · 16 GiB SSD KV disk cache |

---

## Full 6-Engine Head-to-Head Benchmark (Same 85W Laptop)

All engines were benchmarked on the **exact same 85W laptop** with identical prompts and 512K context (except Strata v028 baseline at 1M):

| Engine / Stack | RAM Used | Chinese Q&A (think) | Code (think) | Code (no-think) | 5K Prefill / Decode | 16K Prefill / Decode |
|---|---:|---:|---:|---:|---:|---:|
| **Strata v028** + MTP (baseline, 1M) | 77 GiB | 58.2 tok/s | 63.1 tok/s | — | 1,710 / 57.7 tok/s | 1,355 / 51.7 tok/s |
| **Strata main** + DFlash2 + `HALO_Q4` + WMMA | 45 GiB | — | 65.7 tok/s | — | 1,751 / 61.3 tok/s | 1,856 / 58.4–66.2 tok/s |
| **Talus 2.0** (`talus-pack` + RadixArk DFlash2) | 49 GiB | 65.9 tok/s | 79.1 tok/s | 88.0 tok/s | 1,858 / 72.7 tok/s | 2,011 / 70.9 tok/s |
| **Stock Gufo v0.41.0** + RadixArk DFlash2 | 47 GiB | 80.7 tok/s | 90.5 tok/s | 102.9 tok/s | 2,707 / 98.9 tok/s | 2,686 / 78.0 tok/s |
| **Halogen 0.23.1** (`ht4` + `drafter-v2`, native) | **30–38 GiB** | 72.8 tok/s (`KV8`: 76.4) | 89.1 tok/s | 108.2 tok/s | **2,980** / 78.2 tok/s | **3,010** / 69.4 tok/s |
| 🏆 **Gufo + `I4R128` + On-Policy DFlash2 (`ROW_SCALE=0.65`)** | **42 GiB** | **101.9 tok/s** | **101.6 tok/s** | **143.1 tok/s** | 2,678 / **84.8–103.7 tok/s** | 2,565 / **89.5–97.8 tok/s** |

---

## Key Technical Findings

1. **`I4R128` Hadamard 4-bit Expert Repack (`snailbrainx/qwen4-35b-strix-halo`)**
   - Only repacks the 120 routed MoE experts (`cosine_sim = 0.995429`); dense, attention, GDN, and PLE layers remain untouched.
   - Cuts routed-expert memory traffic on `gfx1151` while preserving full 4-bit intelligence.

2. **On-Policy Distilled DFlash2 (`Q4_K_M`) beats both RadixArk DFlash2 and Pure `Q4_K`**
   - Speculative verification is **mathematically exact** (zero target quality loss).
   - Quantizing `shunmoridev/Qwen4-35B-A3B-DFlash2-OnPolicy-Distill` to `Q4_K_M` (keeping `blk.2/4.ffn_down` in `Q6_K`, 230 MB) significantly outperformed pure `Q4_K_S` on Chinese Q&A (**91.2–101.9 tok/s** vs **77.3 tok/s**, draft acceptance `149/262` vs `123/243`).

3. **`GUFO_DFLASH2_ROW_SCALE=0.65` Sweet Spot**
   - `0.50`: 91.2 tok/s Chinese Q&A, 126.9 tok/s Code, 89.9 tok/s 5K.
   - `0.65`: **101.9 tok/s Chinese Q&A**, **143.1 tok/s Code**, **84.8–103.7 tok/s 5K**.
   - `1.20`: hurts code throughput (drops to 112.9 tok/s).

4. **Why Gufo + I4R128 + DFlash2 beat Halogen `0.23.1` on Single-Stream Decode**
   - Halogen `0.23.1` (`ht4` 18.4 GB + 20.5 GB n-gram + `drafter-v2`) wins on **Prefill (3,010 tok/s at 16K)**, **4-second cold start**, **RAM footprint (30–38 GiB)**, and **8-way concurrency**.
   - However, Halogen's `drafter-v2` is MTP depth-2 (up to 7 draft tokens), whereas Gufo's **On-Policy DFlash2** drafts 16 tokens in parallel per verify pass — delivering **+14% to +33% faster single-stream decode** on this 85W laptop.

---

## Quick Reproduction

### 1. Build Patched Gufo (`gfx1151`)
```bash
git clone https://github.com/snailbrainx/qwen4-35b-strix-halo.git ~/gufo-qwen4
git clone https://github.com/gufo-org/gufo.git ~/gufo-qwen4/gufo
cd ~/gufo-qwen4/gufo && git checkout c4724bfc
git apply ~/gufo-qwen4/patches/gufo-strix-halo.diff
# Build with ROCm + Ninja targeting gfx1151 (see snailbrainx/qwen4-35b-strix-halo for CMake flags)
```

### 2. Repack `UD-Q4_K_XL` → `I4R128` & Quantize On-Policy DFlash2
- Convert `Qwen4-35B-A3B-UD-Q4_K_XL.gguf` using the `I4R128` repacker from `snailbrainx/qwen4-35b-strix-halo`.
- Download `shunmoridev/Qwen4-35B-A3B-DFlash2-OnPolicy-Distill`, convert via `convert_dflash2.py`, and quantize to **`Q4_K_M`** with `llama-quantize`.

### 3. Launch & Benchmark
```bash
chmod +x scripts/launch-gufo-i4r128.sh scripts/bench.py
./scripts/launch-gufo-i4r128.sh

# In another terminal:
python3 scripts/bench.py
```

---

## Credits
- [gufo-org/gufo](https://github.com/gufo-org/gufo)
- [snailbrainx/qwen4-35b-strix-halo](https://github.com/snailbrainx/qwen4-35b-strix-halo) (`I4R128` kernels & patch)
- [shunmoridev/Qwen4-35B-A3B-DFlash2-OnPolicy-Distill](https://huggingface.co/shunmoridev/Qwen4-35B-A3B-DFlash2-OnPolicy-Distill)
- [peonist-ai/halogen-flash-server](https://github.com/peonist-ai/halogen-flash-server), [nsbradley88/talus-public](https://github.com/nsbradley88/talus-public), [Niko1221/Strata](https://github.com/Niko1221/Strata)
