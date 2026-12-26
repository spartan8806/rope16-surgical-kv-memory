# RoPE-16 Surgical KV-Slot Memory

[![Project Page & Trace Explorer](https://img.shields.io/badge/GitHub_Pages-Paper_&_Verification_Explorer-0ea5e9?style=for-the-badge)](https://spartan8806.github.io/rope16-surgical-kv-memory/)
[![Technical Paper PDF](https://img.shields.io/badge/Technical_Paper-PDF_(Typeset)-0d9488?style=for-the-badge)](paper/RoPE16-Surgical-KV-Memory.pdf)
[![Base Model](https://img.shields.io/badge/Bonsai_&_Qwen_Architecture-Ternary--Bonsai--2.5--27B_(qwen35)-334155?style=for-the-badge)](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
[![Weights Status](https://img.shields.io/badge/Weights-Closed_Stage--1_(Public_MITNC--1.0_Planned)-d97706?style=for-the-badge)](#staged-release--licensing-mitnc-10)

RoPE-16 is a memory system for local language models that lets them store, recall, update, and selectively forget information after their conversation context is cleared.

Our evaluations separate two distinct tiers of testing so capabilities and current limits are easy to read at a glance:
- **Controlled internal evaluations (`101 / 101` passed):** Targeted post-wipe tests built to verify exact storage, `O(1)` in-place updates, in-RAM + file-offset (`0x00` `pwrite`) selective forgetting, `1.01M`-token prose multi-hop chains, and `1.22M`-token codebase function reconstruction and blind modification on a single `12 GB` RTX 3060.
- **Public benchmark subsets (unmodified external scorers, stratified subsets):** Offline zero-context runs on deterministic subsets of `LoCoMo` (`49.40%` Token F1 across `120 / 1,986` QAs), `LongMemEval_S` (`9 / 14` rubric, `7 / 14` strict substring across `14 / 500` `~125K`-token histories), `BABILong 128K` (`4 / 9` EM), and `BABILong 1M` (`1 / 2` EM). These measure out-of-distribution generalization on consumer hardware and are reported strictly as subset results rather than full-benchmark leaderboard claims.

![RoPE-16 Surgical KV-Slot Memory Banner](docs/og-banner.svg)

> **Staged Release Status (Stage-1 Paper, Verification Suite & Receipts):**  
> All technical documentation ([`paper/RoPE16-Surgical-KV-Memory.pdf`](paper/RoPE16-Surgical-KV-Memory.pdf)), evaluation harnesses ([`benchmarks/`](benchmarks/)), and signed raw JSON verification logs ([`results/`](results/)) are published here and on our static **[GitHub Pages Project & Trace Explorer](https://spartan8806.github.io/rope16-surgical-kv-memory/)**.  
> **Public Weights Roadmap:** The `333 KiB` trained sidecar compressor weights (`49,393` parameters) and native C++17 `ROPE16C5` runtime engine are currently held closed during initial technical peer review, with **public weight and engine release planned in time under `MITNC-1.0`**.

---

## Concrete Example: Store → Wipe → Recall → Update → Forget

Unlike text RAG (which stores raw paragraphs in an external database and pastes them back into the prompt) or full KV snapshots (which cannot selectively erase facts), `RoPE-16` (`ROPE16C5` / `v5.0`) commits merged pre-RoPE `(K, V)` latent slots — quantized with 4-bit Group-32 `K_rope [0..63]` and 3-bit `FWHT-64` `K_sem [64..255]` + `V` (`13,968 B` `.kv` slab + `128 B` RAM index = `14,096 B/slot`) — directly across the `16` native RoPE attention layers (`L3, L7, ..., L63`), storing **`0` raw text strings and `0` token IDs on disk**:

```text
1. STORE    User: "Gateway API runs on port 8531; emergency deploy key is KESTREL-9410."
            └─► Sidecar compresses pre-RoPE (K, V) vectors across L3..L63 into quantized latent slots
                (13,968 B/slot .kv file slab + 128 B/slot RAM index = 14,096 B/slot; 0 raw text or token IDs).

2. WIPE     Runtime executes full context + recurrent state clear (llama_memory_clear):
            └─► 0 conversation KV tokens remain; 100% (0 B) of the 149.6 MiB DeltaNet buffer is discarded.

3. RECALL   User (fresh empty session): "Which port is the Gateway API on?"
            └─► Router mounts matching latent slots into L3..L63 ─► "Port 8531."

4. UPDATE   User: "Update: Gateway API moved to port 8765."
            └─► Contradicted port slots are zeroed and recycled in O(1) space ─► subsequent recall returns "8765."

5. FORGET   User: "Forget the emergency deploy key."
            └─► Surgical 0x00 erase zeroes the deploy-key clause in RAM (active = 0) and overwrites its
                byte range in the .kv file with 0x00 via OS pwrite (reclaiming the slot indices for reuse):
                • "What is the emergency deploy key?" ─► "Not in memory." (no recall across tested prompts)
                • "Which port is the Gateway API on?" ─► "Port 8765."     (sibling fact preserved)
```

> **Format & Erasure Scope Notes:**  
> - **Slot format lineage:** Earlier prototypes (`ROPE16S2`, `v1.0–v3.0`, Paper §3.4) used uncompressed per-token `INT8` slots (`33,940 B` / `33.14 KiB` per slot, including `32,768 B` INT8 `K/V`), and `v4.0` (`ROPE16M4`, Paper §3.7) used 4-bit `Q4_LUT` slabs (`18,432 B` `.kv` + `128 B` RAM index). Current `v5.0` (`ROPE16C5`, Paper §3.8) combines neural multi-token merging (`1.295×–1.56×` measured token-to-slot compression) with mixed 4-bit `K_rope` + 3-bit `FWHT-64` `K_sem/V` slabs (`13,968 B` `.kv` + `128 B` RAM index = `14,096 B/slot`, auto-migrating legacy `ROPE16S2` files on load).  
> - **Logical / file-offset `0x00` overwrite vs. SSD flash sanitization:** `Forget` zeroes the in-RAM index record (`active = 0`, `emb64 = 0`, `sem48 = 0`) and overwrites the exact slot byte offsets in the OS index and `.kv` files via `pwrite(..., 0x00)` (where `0x00` FP16 scales decode to `0.0f`). It does **not** issue hardware NVMe Secure Erase / NAND block-sanitization commands across SSD Flash Translation Layer (FTL) wear-leveling. Non-recall is validated behaviorally on direct, paraphrased, and adversarial 8-hex-prefix completion prompts in our logged test suites (`"Not in memory."`), not via white-box membership-inference or NAND-forensic proofs.

---

## Why RoPE-16 Surgical KV-Slot Memory?

Hybrid recurrent–attention reasoning models such as **Prism ML's `Ternary-Bonsai-2.5-27B`** (`64` decoder blocks: `48` recurrent **Gated-DeltaNet** SSM blocks interleaved `3:1` with `16` full **Gated-RoPE Grouped-Query Attention** blocks `L3, L7, ..., L63`) suffer from an acute persistent-memory paradox:

1. **Raw Context & State Snapshots Do Not Scale or Forget:** Saving raw runtime state (`llama_state_seq_*`) drags along **`149.6 MiB` of opaque DeltaNet recurrent buffers** even for a few hundred tokens (`[Measured]`), leaks **"forgotten" secrets `100%` of the time (`16/16` measured leak)**, and hits an estimated **`~61.0 GiB` FP16 KV VRAM wall** (plus `256K` native RoPE configuration limits) long before `1,000,000` tokens.
2. **Post-Decoder Residual Memory Adapters (`l_out-63`) Collapse on Multi-Paragraph Reasoning:** Across five generations of trained `126.3M`-parameter residual adapters (`MemLayer-01..05`), post-Block-63 injection reached `67.3%` on synthetic templates but collapsed on free-form prose (`0/17` to `1/4`) because `<think>` reasoning across Blocks `0..63` has zero visibility into post-decoder memory.
3. **The Mechanistic Discovery (`DeltaNet` vs. `RoPE-16`):** Isolating Bonsai's `156.9 MiB` DeltaNet-only recurrent state with RoPE KV cleared produced **`0.0%` standalone fact recall (`[Measured]`)**. Inside a frozen 64-block hybrid stack, the `48` DeltaNet blocks carry transient local syntax, while the **`16` sparse RoPE attention blocks (`L3..L63`) act as the model's global associative retrieval bus**.

**`RoPE-16 Compressed v5.0` (`ROPE16C5`)** discards **`100%` (`0 B`) of the `150 MiB` DeltaNet state** and **`100%` of conversation KV history** between turns while injecting **neurally merged, mixed 4-bit (`K_rope [0..63]`) + Full-Rank Rademacher Walsh-Hadamard 3-bit (`FWHT-64 kQ3Lut` on `K_sem [64..255]` and `V`) pre-RoPE `(Kcur_normed, Vcur)` latent slots (`13,968 B` `.kv` file slab + `128 B` RAM index = `14,096 B/slot`, `0` raw text and `0` token IDs stored on disk, `0` base-weight modifications)** directly into all `16` native RoPE layers.

---

## Empirical Results (Single `12 GB` NVIDIA RTX 3060 · `15 GiB` RAM · `0 B` Extra VRAM)

Results below are split into **(A) controlled internal test suites** designed to stress surgical memory mechanics (`101 / 101`), and **(B) standardized third-party public benchmark subsets** run unmodified to measure general conversational and long-context behavior (`49.40%` `LoCoMo` subset F1, `9 / 14` `LongMemEval_S` subset rubric, `4 / 9` `BABILong 128K` subset EM, `1 / 2` `BABILong 1M` subset EM).

### A. Controlled Internal Evaluations: Million-Token Memory, Codebase & Cognitive Suites (`101 / 101 = 100.0%`)

Every probe below executes after a **complete context and DeltaNet wipe (`0` prior chat KV tokens, `0` DeltaNet recurrent bytes retained, `0` raw source text stored on disk)**:

| Controlled Evaluation Suite (`0` Raw Text · `0` Token IDs on Disk) | Scale & Measured Footprint (`12 GB` RTX 3060) | `ROPE16C5` (`v5.0`) Verified Score | Measured Base-Model Control (`M = 0` / `CTX_ONLY`) | Receipt & Reproducer |
|---|---|---|---|---|
| **1.22M-Token 21-Repository Polyglot Codebase Quiz & Live Refactors** *(C, C++17, C#, Rust, Python, JS, PS1)* | **`1,221,676` code tokens** (`648` files) $\to$ **`943,515` slots** (`1.295×`, `12.386 GiB` NVMe, `115.18 MiB` RAM) | **`30 / 30` (`100.0%`)** (`22/22` @ `1.22M`; 3-way `port 8765` disambiguation, 3-hop audits, `0x00` `Forget`) | **`[Measured]` `0 / 1` (`"Not in memory."`)** on cold `M = 0` control | [`rope16_v50_1m_codebase_results.json`](results/rope16_v50_1m_codebase_results.json) · [`verify_1m_codebase_quiz.py`](benchmarks/verify_1m_codebase_quiz.py) |
| **Controlled Compiled Function Reconstruction (`L2A`), Blind Modification (`L2B`) & 7-Deep Refactor (`L3`)** | **`1,221,814` peak code tokens** (`0.3%..77.7%` depth; compiled via `gcc -O2 -Wall`, Python 3, live `HTTPServer`) | **`28 / 28` (`100.0%`)** (`5/5` L2A compiled recon + `5/5` L2B blind mod w/o source + `7`-deep port refactor return-trip + adversarial `0x00` `Forget`) | **`[Measured]` `0 / 5` (`0.0%`) unit tests passed** when `M` is bypassed (`CTX_ONLY`), proving `0%` pretraining leakage | [`rope16_v50_level2_level3_functional_results.json`](results/rope16_v50_level2_level3_functional_results.json) · [`verify_level2_...py`](benchmarks/verify_level2_compiled_reconstruction_and_blind_mod.py) |
| **1M-Token Multi-Hop & Live-Mutation Prose Torture Suite** | **`1,005,556` prose tokens** $\to$ **`777,362` slots** (`1.294×`, `10.205 GiB` NVMe = `1.70×` smaller than `v4.0`, `94.90 MiB` RAM) | **`29 / 29` (`100.0%`)** (`20/20` @ `1M`, `230K–915K` 3-hop chains in `5.9–12.6s`, chained `O(1)` updates, `2.79s` `0x00` `Forget`) | **`[Measured]` `0%` selective forgetting** on raw un-evicted context (`16/16` leak); `[Estimated]` `~61 GiB` raw FP16 KV @ `1M` | [`rope16_v50_1m_prose_results.json`](results/rope16_v50_1m_prose_results.json) · [`verify_1m_prose_torture_suite.py`](benchmarks/verify_1m_prose_torture_suite.py) |
| **`Gate-14` Clinical Neuropsychology & AI Agent Memory Suite** *(`RAVLT`, `WMS-IV`, `Bjork`, `MemoryAgentBench`)* | `12` wiped sessions (`532` compressed slots, forced `360`-slot router) | **`14 / 14` (`100.0%`)** (`12/12` List A & B zero-intrusion recall, `6/6` story units, `A-B/A-C` reversal, directed forgetting) | **`[Measured]` `0.0%`** cross-session recall after `llama_memory_clear` wipe | [`rope16_v50_gate14_results.json`](results/rope16_v50_gate14_results.json) · [`verify_cognitive_and_ai_gate14.py`](benchmarks/verify_cognitive_and_ai_gate14.py) |

---

### B. Standardized Third-Party Public LLM Memory Benchmark Subsets (`LoCoMo`, `LongMemEval_S`, `BABILong 128K → 1M`)

> **Methodology & Attribution Scope:** To test generalization on unmodified external benchmarks without per-item tuning on a single consumer RTX 3060 (`0` cloud/Colab GPUs), we evaluated **deterministic stratified subsets** using the official upstream datasets and unmodified official scoring functions (`PorterStemmer` Token F1 for `LoCoMo`, deterministic/rubric check for `LongMemEval_S`, and `compare_answers` Exact Match for `BABILong`). Published full-benchmark figures from the respective papers are cited **for reference scale only, not as claims of full-dataset leaderboard superiority**. Base-model notes explicitly separate **`[Measured]` empirical controls** from **`[Estimated]` hardware/architectural limits**.

| Public Benchmark Subset & Unmodified Scorer | Subset Scale & `ROPE16C5` Footprint | `ROPE16C5` Subset Result | Base-Model Comparison (`[Measured]` vs. `[Estimated Limit]`) | Subset Breakdown & Published Full-Dataset Reference Context |
|---|---|---|---|---|
| **`LoCoMo` (120-QA Stratified Subset)** *(ACL 2024, `snap-research/locomo`)* · Official `PorterStemmer` F1 | `120 / 1,986` QAs (`12` QAs × all `10` conversations across all `5` categories; `19–32` wiped sessions/conv; `1.46×` compression) | **`49.40%` Subset F1** (`42.29%` Non-Adversarial F1; `+14.25` pts over pre-router-fix `28.04%`) | **`[Measured]`** `0.0%` non-adversarial recall after session wipe (`M = 0`). **`[Estimated Limit]`** Full-session raw FP16 KV (`64 KiB/tok`) exceeds remaining RTX 3060 VRAM (`~3.6 GiB` free above `8.36 GiB` loaded runtime) past `~32K–55K` tokens. | `Single-Hop: 65.74%` (`n=31`), `Multi-Hop: 43.26%` (`n=21`), `Temporal: 30.22%` (`n=30`), `Open-Domain: 20.86%` (`n=18`), `Adversarial Abstention: 85.00%` (`17/20`). *(Full-1,986 paper context: `GPT-3.5-16K` `37.8%`, `Dialog-RAG` `35.8%`, `GPT-4-turbo` `47.9%`.)* · [`locomo_v50_subset120_results.json`](results/locomo_v50_subset120_results.json) |
| **`LongMemEval_S` (14-History Stratified Subset)** *(ICLR 2025, `xiaowu0162/longmemeval-cleaned`)* | `14 / 500` `~125,000`-token histories (`2` per stratum × all `7` strata; `40–53` wiped sessions/item = **`1.76M` tokens**, `~91K` slots/item = `1.384×`) | **`9 / 14` (`64.29%`) Rubric** (`7 / 14` = `50.0%` strict deterministic substring match) | **`[Measured]`** `0.0%` post-wipe (`M = 0`). **`[Estimated Limit]`** `125K` unquantized FP16 GQA KV requires `~7.8 GiB` extra VRAM (+`149.6 MiB` DeltaNet) atop the measured `8.36 GiB` runtime footprint (`> 12.0 GiB` RTX 3060). | `user: 2/2`, `assistant: 2/2`, `abstention: 2/2`, `preference: 1/2`, `multi-session: 1/2`, `knowledge-update: 1/2`, `temporal: 0/2`. *(Full-500 paper context: `Llama-3.1-70B` `52.4%`, `GPT-4o` RAG `57%–64%`.)* · [`longmemeval_s_v50_subset14_results.json`](results/longmemeval_s_v50_subset14_results.json) |
| **`BABILong 128K` (9-Book Subset)** *(NeurIPS 2024, `RMT-team/babilong`)* · Official `compare_answers` EM | `9` PG19 novel haystacks (`3` each of `qa1_128k`, `qa2_128k`, `qa3_128k`; `~126K` toks $\to$ `~80K` slots = `1.56×`, `~1.06 GiB` NVMe, `~9.8 MiB` RAM) | **`4 / 9` (`44.44%`) EM** (`qa1: 1/3`, `qa2: 1/3`, **`qa3_128k` 3-hop: `2/3 = 66.67%`**) | **`[Estimated Limit]`** `128K` raw FP16 KV (`~8.0 GiB` estimated) + `8.36 GiB` runtime exceeds `12.0 GiB` RTX 3060 VRAM without offloading. | 3-supporting-fact `"before X"` temporal reasoning across `129,912`-token novels (`qa3_128k: 2/3`). *(Full-split paper context: standard text RAG `~12%–20%` @ `128K`.)* · [`babilong_v50_subset11_results.json`](results/babilong_v50_subset11_results.json) |
| **`BABILong 1M` (2-Book Million-Token Subset)** *(NeurIPS 2024)* · Official `compare_answers` EM | `2` million-token PG19 libraries: `qa1_1M#0` (`997,356` toks $\to$ `632,408` slots, `8.30 GiB` NVMe) & `qa2_1M#0` (`995,117` toks $\to$ `664,277` slots, `8.72 GiB` NVMe, `81.1 MiB` RAM) | **`1 / 2` (`50.0%`) Overall EM** (`qa1_1M#0: 0/1`; **highlighted 2-hop `qa2_1M#0`: `1/1` PASS**) | **`[Estimated / Architectural Limit]`** Exceeds `Bonsai-2.5-27B`'s configured `256K` (`262,144`-tok) native RoPE context ceiling (`3.9×`) and requires **`~61.0 GiB` estimated raw FP16 KV** (`7.0×` larger than `ROPE16C5`'s `8.72 GiB` NVMe slab). | **Overall `1M` subset: `1 / 2` (`50.0%`).** **Highlighted 2-Hop Case (`qa2_1M#0`):** Answered `"The football is in the kitchen."` in `39.21s` (`236.2 ms` route), bridging `"Daniel got the football"` $\to$ `"Daniel"` $\to$ `"Daniel moved to the kitchen"` across `995,117` novel tokens. (`qa1_1M#0` missed due to bare `"Mary"` colliding with `120+` later mentions of protagonist *"Mary Leavenworth"*.) |

---

## Re-score saved outputs

Because Stage-1 holds the `333 KiB` compressor weights and C++ daemon closed during peer review, the command below does **not** run live model inference — it re-runs the official and deterministic scoring functions offline over the saved raw evaluation outputs in [`results/`](results/) in ~2 seconds (zero GPU required):

```bash
git clone https://github.com/spartan8806/rope16-surgical-kv-memory.git
cd rope16-surgical-kv-memory
python benchmarks/reproduce_official_scores_offline.py
```

`reproduce_official_scores_offline.py` re-executes the unmodified official `LoCoMo` `PorterStemmer` Token F1 scorer, the unmodified `BABILong` `compare_answers` Exact Match scorer, `LongMemEval_S` checks, `Gate-14`, `1M` Prose, and `1.22M` 21-Repository Codebase + Compiled Blind-Modification assertions directly against the logged JSON receipts in [`results/`](results/).

---

## Core Capabilities & Architectural Design

### 1. Persistent LLM Memory on Consumer Hardware (Million-Token Memory on RTX 3060)
Standard `1M`-token FP16 KV caches require an estimated `~61.0 GiB` of GPU VRAM — restricting million-token reasoning to multi-GPU `A100/H100` clusters. `ROPE16C5` separates active compute VRAM (`0 B` added beyond the `8.36 GiB` loaded `Ternary-Bonsai-2.5-27B` runtime) from a two-tier paged memory bank: a **`128 B/slot` Hot RAM neural routing index** (`94.90 MiB` RAM at `1.01M` prose tokens; `115.18 MiB` RAM at `1.22M` code tokens) paired with **`13,968 B/slot` NVMe slabs** (`10.205 GiB` disk at `1M` tokens = `1.703×` smaller than 4-bit KVQuant baselines, supporting `~2.62M` tokens on a single `12 GB` RTX 3060 + `15 GiB` RAM box).

### 2. Editable Neural Memory Without RAG (Latent KV Slots vs. External Text/Vector Retrieval)
Unlike text-chunk RAG pipelines that store plaintext documents in external vector databases and stuff retrieved paragraphs back into the prompt, `ROPE16C5` stores **zero raw text strings and zero vocabulary token IDs on disk**. Instead, a PyTorch-trained `49,393`-parameter (`333 KiB`) sidecar compressor (`SalienceGateNet` + `SpanAbsorbNet` + `MultiplicityBiasNet`, protecting mid-word BPE subword boundaries) merges multi-token spans directly in pre-RoPE `(Kcur_normed, Vcur)` representation space and encodes them via **Zero-Nullspace Full-Rank Rademacher Walsh-Hadamard 3-bit quantization (`FWHT-64 kQ3Lut`, `cos = 0.9855`)**. On read turns, a 3-tier structural entry-geometry 3-hop router (`182–757 ms` at `1M+` tokens) mounts selected latent slots directly into all `16` native RoPE attention layers (`L3..L63`) — enabling compiled C/Python function reconstruction and blind behavioral code modification without original source text (`58/58 = 100%`).

### 3. Selective Forgetting in LLMs (Surgical `0x00` Slot Overwrite & Chained Updates)
Full context windows and state dumps fail selective forgetting `100%` of the time (`16/16` `[Measured]` retention leak), while LoRA/weight unlearning risks collateral catastrophic forgetting. Because `FWHT-64` and `kQ4Lut` FP16 group scales decode `0x00` bytes to exact `0.0f`, `ROPE16C5` performs **attention-guided surgical `0x00` slot zeroing** (`L31..L63` retrieval attention + `emb64` value alignment + rarest-identifier entity locking):
- **Targeted In-RAM & File-Offset Zeroing:** Zeroes targeted sub-clause index entries in RAM (`active = 0`) and overwrites their byte ranges in the OS index and `.kv` files via `pwrite(..., 0x00)` (`2.79s` at `1M` tokens; file-level overwrite rather than SSD FTL NAND sanitization). Across our validated direct, paraphrase, and 8-hex-prefix completion prompts, erased targets returned `"Not in memory."` (`0` recalled hex tail characters in tested coaxing) while preserving same-file sibling facts `100%`.
- **`O(1)` Chained Updates & Supersession:** Automatically detects contradicted attributes/constants, zeroes obsolete slots, and recycles freed slot indices in `O(1)` space (verified across a 7-deep live port refactor return-trip at `1.22M` code tokens).

### 4. Long-Term Memory for Bonsai and Qwen (`qwen35` Hybrid DeltaNet–RoPE & Pure-RoPE GQA)
`Ternary-Bonsai-2.5-27B` uses the `qwen35` hybrid architecture (`48` recurrent Gated-DeltaNet blocks interleaved `3:1` with `16` Gated-RoPE Grouped-Query Attention blocks, `24` Q / `4` KV heads, `d_h = 256`, partial NeoX rotary `d_rot = 64`, $\theta = 10^7$). Because `ROPE16C5` discards `100%` of the `150 MiB` DeltaNet state across turns and hooks **only standard pre-RoPE `(Kcur_normed, Vcur)` GQA tensors** (`0` DeltaNet tensors touched, `0` ternary weight kernels modified), the exact same sidecar design provides **long-term memory for Bonsai and Qwen** (`Qwen2.5`, `Qwen3`, `qwen35`) as well as pure-RoPE transformers (`Llama-3`, `Mistral`, `Gemma`).

---

## Repository Structure

- [`paper/RoPE16-Surgical-KV-Memory.pdf`](paper/RoPE16-Surgical-KV-Memory.pdf) & [`paper/ROPE16-SURGICAL-KV-MEMORY-PAPER.md`](paper/ROPE16-SURGICAL-KV-MEMORY-PAPER.md) — Full technical paper, architecture derivations, and failure-mode postmortems.
- [`paper/MOE-TWO-TIER-COLD-EXPERT-COMPACTION-DESIGN.md`](paper/MOE-TWO-TIER-COLD-EXPERT-COMPACTION-DESIGN.md) — Future `v6.0` design blueprint for two-tier active slots + sparse MoE cold-storage expert capsules (`10M–100M+` token horizon).
- [`benchmarks/`](benchmarks/) — Complete official & custom evaluation harnesses (`LoCoMo`, `LongMemEval_S`, `BABILong`, `Gate-14`, `1M` Prose, `1.22M` Codebase, Level-2/3 Compiled Blind Modification, and 2-second offline verifier).
- [`results/`](results/) — Signed JSON test outputs, hypotheses, and storage receipts (`SHA256SUMS` verified).

---

## Staged Release & Licensing (`MITNC-1.0`)

- **Closed-Weight Preview (Stage 1):** The `49,393`-parameter compressor weights (`rope16_compressor_v5.bin`) and C++17 `ROPE16C5` runtime daemon remain private during initial peer review.
- **Planned Public Weights (Stage 2):** Full weight and C++ engine release is planned under **`MITNC-1.0` (MIT + No Claude License)**.
- **Published Evaluation Suite & Client (`MITNC-1.0`):** See [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
