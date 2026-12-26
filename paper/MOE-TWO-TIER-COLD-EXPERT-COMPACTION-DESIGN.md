# Two-Tier Active Memory & Sparse MoE Cold-Storage Expert Compaction (`RoPE-16 + Cold-MoE` Design Blueprint)

**Status:** Architectural Design Sketch ONLY (Not Yet Implemented — `ROPE16C5` remains the active system under validation)  
**Date:** December 26, 2026  
**Author / Concept Origin:** spartan8806 (Two-Tier MoE Cold-Weight Storage + Hybrid Semantic & Access-Frequency Compaction) & Antigravity (Systems Formalization)  
**Target Horizon:** Future `v6.0` Phase (Post-`ROPE16C5` Benchmark & Staged Release)

---

## 1. Motivation: The Looming Physical Ceiling Beyond `ROPE16C5`

`ROPE16C5` (`v5.0`) solved the **1M+ token consumer-GPU barrier** by separating active inference VRAM (`0 B` added beyond the `9.6 GiB` frozen `Ternary-Bonsai-2.5-27B` model) from persistent compressed RoPE-16 KV slots paged on NVMe (`14,080 B/slot`, `~10.2 GiB` per `1M` prose tokens, `94.9 MiB` system RAM CSR index). On `rtx3060-node` (`~29 GiB` free disk), `ROPE16C5` comfortably holds **`~2.62 million` tokens** with lossless retrieval and zero context compaction.

However, as a persistent lifelong memory architecture scales from **`1M` tokens $\to$ `25M` $\to$ `100M+` tokens** across months of continuous operation, a single flat tier of raw compressed KV slots eventually encounters three structural ceilings:

1. **Linear Storage & Index Accumulation:** Even at `ROPE16C5`'s `5.97×–7.35×` compression over raw FP16 KV cache, `100M` lifetime tokens would occupy **`~1.02 TiB`** of SSD space and **`~9.5 GiB`** of always-resident CSR metadata RAM (`128 B/slot`).
2. **Routing Scan Scaling:** Linear or flat-CSR clause scoring stays under `250 ms` at `1M` tokens (`~160K` clauses), but grows into multi-second routing latency at `15M–50M` clauses unless hierarchical coarse-grained pruning sits above individual clauses.
3. **Episodic Redundancy vs. Consolidated Knowledge:** Over weeks of real usage, `80%–90%` of raw history consists of closed project contexts, historical debugging logs, or background domain material that no longer needs permanently resident per-token KV slots—yet cannot simply be deleted (as in Test #10's old `4,079`-slot wraparound eviction) without causing silent amnesia.

### Core Architectural Insight
Instead of treating overflow purely as *"delete old slots"* or *"page an ever-growing flat KV file forever,"* memory is split into **two functionally distinct neural tiers**:

- **Tier 1 — Hot Active Working Memory (`ROPE16C5` Verbatim Slot Pool):** Fast, mutable, token-exact compressed RoPE-16 KV slots for active context, recent episodes, and high-frequency operational rules.
- **Tier 2 — Sparse MoE Cold-Storage Memory Experts (`Cold-MoE` Weight Capsules on SSD / HDD):** A bank of modular, self-contained **Cold Memory Experts** living asleep on SSD or high-capacity HDD (`0 B` VRAM, `0 FLOPs` while cold). When Tier 1 approaches hardware capacity, cold domain clusters are **compacted into discrete MoE expert modules** and unmounted to disk, leaving behind a kilobyte-scale **Hot Router Manifest** so the model always knows *what* lives inside every cold expert and *when* to dynamically mount and activate one.

---

## 2. High-Level Architecture Overview

```mermaid
flowchart TD
    Q["Incoming User Prompt / Mid-Thought Hidden State"] --> R["Always-Hot Two-Level Router\n(Tier-1 CSR Index + Tier-2 Cold-MoE Manifests in RAM)"]

    subgraph T1["Tier 1: Hot Active Working Memory (Bounded Fast NVMe + RAM Index)"]
        P["Pinned Operational Rules & Invariants\n(High Access-Freq + High Cross-Topic Breadth)"]
        W["Active Episodic & Codebase Slots\n(ROPE16C5 14,080 B/slot Verbatim KV)"]
    end

    subgraph T2["Tier 2: Sparse MoE Cold-Storage Expert Bank (Cold SSD / HDD — 0 VRAM When Idle)"]
        E1["Cold Expert E_01\n(Archived Repo A Capsule)"]
        E2["Cold Expert E_02\n(Archived Legal/Docs Capsule)"]
        E3["Cold Expert E_03\n(Historical Sessions Q1–Q2)"]
        EN["Cold Expert E_M\n(... Hundreds/Thousands on Disk)"]
    end

    R -->|"Always Consulted (< 1 ms)"| P
    R -->|"Clause Graph Hop-1/Hop-2"| W
    R -->|"Top-k Gate (k = 0..2) Crosses τ_wake"| T2

    E1 -.->|"Async PCIe Stream (~5–20 ms)\ninto Fixed 32 MiB Staging Slot"| MNT["Dynamic MoE Sidecar Hook\n(Mounted into Frozen Bonsai RoPE Blocks L3..L63)"]
    P --> MNT
    W --> MNT

    W -->|"Capacity Watermark Reached\n(Background Compactor: Low Freq + Cohesive Cluster)"| COMP["Offline / Idle-Cycle Expert Distiller"]
    COMP -->|"Writes ColdExpert_m.bin + Registers 3 KiB Manifest"| T2
```

---

## 3. Tier 2 Anatomy: What Is a "Cold-Storage MoE Expert" Physically?

A classic failure mode of pure parametric compression (e.g., naive fine-tuning or LoRA memorization) is **literal blurring**: MLP/LoRA weights excel at absorbing domain structure, API patterns, and conceptual relationships, durable across `100K+` tokens in just a few megabytes, *but* they blur arbitrary high-entropy literals (exact port numbers like `8531`, SHA-256 prefixes, dates, or uncommon proper names). Conversely, raw KV slots preserve exact literals effortlessly, *but* cost `~10.2 GiB` per million tokens.

To get **MoE-grade `50×–150×` compaction** *without* losing exact identifiers, each Tier-2 Cold Expert $E_m$ (`ColdExpert_m.bin` on SSD/HDD) is structured as a **Hybrid MoE Memory Capsule** (`~12–24 MiB` per `100,000–200,000` archived tokens, down from `~1.0–2.0 GiB` of `ROPE16C5` slots):

| Capsule Component | Physical Form on Disk | Size per `100K` Tokens | Role When Mounted into Frozen Bonsai |
| :--- | :--- | :---: | :--- |
| **1. Sparse Fast-Weight Expert Adapter ($\Delta W_m$)** | Rank-$r$ ($r = 32$) INT8/BF16 LoRA or compact SwiGLU MoE sub-expert attached in parallel across upper-middle synthesis blocks (`L19..L59`) | `~8.0 MiB` | Encodes dense domain semantics, multi-file architectural relationships, schemas, and procedural patterns as true sparse MoE weights: $h^{(l)} \leftarrow h^{(l)} + g_m(x)\, B_m^{(l)} A_m^{(l)} h^{(l)}$. |
| **2. Orthogonalized Landmark Super-Slots ($S_m$)** | `512–1,024` ridge-compressed RoPE-16 `ROPE16C5` super-slots (`512 × 14,080 B`) | `~6.9 MiB` | Compresses `~75,000` redundant prose/code slots via Orthogonal Matching Pursuit / principal-subspace projection across the 16 RoPE layers (`L3..L63`)—requiring **zero full-model backprop**. |
| **3. Exact Literal & Entity Anchor Vault ($A_m$)** | `128–256` untouched high-surprise `ROPE16C5` verbatim slots (`fl & 2` entities, numbers, ports, signatures) | `~1.8–3.5 MiB` | Preserves 100% bit-exact recall on high-entropy literals (`ports`, `UUIDs`, `dates`, `constants`) that parametric weights alone would blur. |
| **Total Cold Capsule (`ColdExpert_m.bin`)** | **Single contiguous sequential-read `.bin` file on SSD/HDD** | **`~16.7–18.4 MiB`** | **`~60×` smaller than `ROPE16C5` (`~1.02 GiB`) and `~360×` smaller than raw FP16 KV (`~6.1 GiB`)!** |

> **Zero-Autograd Edge Compatibility (`rtx3060-node` Mode):** Because `Ternary-Bonsai-2.5-27B` runs quantized (`PTQ1_0`) on a 12 GB RTX 3060, Component 2 + Component 3 (`~10 MiB` Landmark Super-Slots + Verbatim Literal Anchors) can be distilled **100% algebraically on CPU** using the existing `L3..L63` hidden/KV projections with zero GPU backpropagation. When a training GPU (or layer-wise local least-squares solver) is available, Component 1 ($\Delta W_m$ fast-weight MoE adapter) adds true parametric weight synthesis on top.

---

## 4. The Routing Problem: How Does the Model Know What Is Inside Cold Storage & When to Wake It?

When `1,000` Cold Experts (`100M+` archived tokens) are sitting cold on an SSD or HDD, the engine cannot load their weights to test relevance. Instead, every Cold Expert $E_m$ leaves behind a **`~3.2 KiB` Always-Hot Expert Manifest ($D_m$)** pinned permanently in system RAM (`1,000` cold experts = **`3.2 MiB` total RAM**):

### 4.1 The `3.2 KiB` Always-Hot Expert Manifest ($D_m$)
1. **Multi-Centroid Neural Router Keys ($G_m \in \mathbb{R}^{16 \times 64}$, `2,048 B` FP16):**
   - A single average embedding vector over `100K` tokens collapses into generic mud. Instead, spherical $k$-means extracts **$K = 16$ orthogonal sub-topic medoids** in Bonsai's query/hidden router space (`emb64` + `sem48`).
   - Router affinity is evaluated via max-sim gating:
     $$s_{\text{neural}}(q, E_m) = \max_{j \in \{1..16\}} \frac{\langle q_{\text{router}},\, G_{m,j} \rangle}{\|q_{\text{router}}\|\,\|G_{m,j}\|}$$
2. **Exact Entity & Symbol Cuckoo/Bloom Sketch (`768 B`):**
   - Hashes every proper noun, repository name, function identifier, file basename, and numeric constant stored inside $E_m$ (`< 0.1%` false-positive rate, **`0%` false-negative rate**).
   - Even if a prompt shares almost no topical prose with an archived expert (e.g., *"What port did `claudeos_bridge` bind to?"*), an exact symbol match spikes $s_{\text{lex}}(q, E_m)$ in **`< 200 nanoseconds`**.
3. **Temporal, Provenance & Tombstone Header (`384 B`):**
   - Creation/archive epoch timestamps, source domain tags, supersession generation IDs, and a `256`-bit **Live Tombstone Mask** for zero-latency `Forget` / `Correct` invalidation without immediate disk rewrites.

### 4.2 Two-Phase Wake Mechanism (Pre-Prefill + Mid-Thought Speculative Trap)
A subtle challenge in MoE memory routing is that **the user's initial prompt doesn't always name the cold concept directly**—sometimes the model only discovers *halfway through reasoning* that it needs an archived module. Therefore, cold expert activation operates at two hooks:

1. **Hook A — Pre-Prefill Router (`0.2 ms` CPU Gate Before Token 0):**
   - Evaluates incoming prompt vectors + entity hashes against all hot manifests $D_{1..M}$.
   - If $\text{Gate}(q, D_m) > \tau_{\text{wake}}$, issues an asynchronous sequential `pread()` for the top-$k$ (`k \in \{1, 2\}`) `ColdExpert_m.bin` files (`~17 MiB` $\implies$ **`~5 ms` on NVMe**, **`~35 ms` on SATA SSD**, **`~110 ms` on spinning HDD**—completely hidden behind prompt tokenization and early layers `L0..L2`).
   - If no cold expert crosses $\tau_{\text{wake}}$ (`k = 0`), **zero bytes are read from Tier 2** and inference runs at pure Tier-1 speed.
2. **Hook B — Mid-Reasoning Hidden-State Trap (`L31` `<think>` Monitor):**
   - While Bonsai generates `<think>` tokens, a lightweight linear router head monitors the clause-averaged `L31` hidden state $\bar{h}^{(31)}$ every `24` generated tokens against $G_{1..M}$.
   - If `<think>` pivots toward a secondary dependency sitting in cold storage, the daemon pauses decode at the clause boundary for `~15 ms`, mounts the newly woken Cold Expert into the `32 MiB` staging buffer, refreshes the RoPE KV anchor view, and lets Bonsai finish its thought grounded in the woken expert.

---

## 5. Hybrid Compaction & Tiering Policy: Semantic Cohesion $\times$ Access Frequency

Who decides *what* stays hot in Tier 1 versus *what* gets compacted into a Tier-2 Cold Expert—and *how* do we avoid stalling live chat while compacting?

### 5.1 Why Neither Semantic Similarity Nor Frequency Alone Is Enough
- **Pure Recency / LRU fails** because foundational project facts or standing constraints stated on Day 1 get evicted even though they still govern Day 60.
- **Pure Semantic Clustering fails** on **global operational rules** (the author's token-budget example): Consider a standing instruction such as *"Try to keep all replies under 400 tokens"* or *"Never alter `parent.gguf`."* Lexically and semantically, that rule looks completely unrelated to *"Debug this WebSocket handshake"* or *"Summarize the harvest festival ledger."* A purely topic-clustered compactor would see that the token-budget rule doesn't match the current topic cluster, sweep it into a cold disk expert, and fail to wake it on unrelated topics!
- **Pure Access Frequency fails** if retrieved noise counts as an "access": a generic clause that accidentally gets routed into the window but receives **zero actual upper-layer attention** shouldn't be immortalized.

### 5.2 Attention-Verified Utility Score & The Four-Quadrant Policy
Every Tier-1 entry/clause $c$ maintains four lightweight telemetry scalars updated **for free** from existing `ROPE16C5` routing and `L47..L63` attention readouts (zero extra LLM calls!):

1. **Attention-Verified Access Frequency ($F_{\text{EMA}}(c)$):** Exponential moving average incremented *only* when clause $c$ is routed **and** receives real upper-layer RoPE attention mass ($\max_{l \in \{47..63\}} \alpha_l(c) > \tau_{\text{attn}}$).
2. **Cross-Topic Breadth Entropy ($H_{\text{topic}}(c)$):** Shannon entropy over the distinct query topic clusters on which $c$ received upper-layer attention. High $F_{\text{EMA}}$ + High $H_{\text{topic}}$ automatically identifies **topic-independent operational rules & behavioral constraints**!
3. **Recency Decay ($R(c) = e^{-\lambda \Delta t}$):** Protects freshly ingested context during active multi-turn work before usage statistics stabilize.
4. **Explicit Pin / Supersession State ($P(c) \in \{0, 1\}$):** Immediate boost for user-declared persistent rules (`"always"`, `"from now on"`, system invariants) and immediate `0` drop when superseded by a newer correction.

The composite **Tier-1 Residency Score** is:
$$U(c) = w_f \cdot F_{\text{EMA}}(c) \;+\; w_h \cdot \bigl(F_{\text{EMA}}(c) \cdot H_{\text{topic}}(c)\bigr) \;+\; w_r \cdot R(c) \;+\; w_p \cdot P(c)$$

When Tier-1 slot occupancy crosses the **High Watermark** (e.g., `85%` of configured hot NVMe budget), an **asynchronous background compactor thread** (never blocking active user turns!) classifies entries across four deterministic quadrants:

| Quadrant | Telemetry Signature | Action Taken | Concrete Example |
| :--- | :--- | :--- | :--- |
| **Q1: Global Rules & Standing Invariants** | **High $F_{\text{EMA}}$ + High Cross-Topic Breadth $H_{\text{topic}}$** (or explicit rule marker) | **Pin in Tier-1 Rule Bank** (`< 4,096` slots = `56 MiB`, never evicted to cold disk) | *"Stay under a 500-token limit"*, user coding preferences, safety/port invariants. |
| **Q2: Active Project Working Set** | **High $F_{\text{EMA}}$ or High Recency $R(c)$ + Narrow Semantic Cluster** | **Keep in Tier-1 Hot `ROPE16C5` Slots** (full verbatim token fidelity) | The repository currently being refactored or today's multi-session dialogue. |
| **Q3: Dormant Cohesive Knowledge** | **Low $F_{\text{EMA}}$ + Low Recency + High Intra-Cluster Semantic Cohesion** | **Compact into Tier-2 Cold MoE Expert $E_m$** on SSD/HDD; register `3.2 KiB` Hot Manifest $D_m$; reclaim Tier-1 slots | Last month's `150K`-token ingested codebase, completed benchmark corpus, archived documentation. |
| **Q4: Superseded / Dead Chatter** | **Superseded by correction OR Zero attention hits across `N` decay epochs + low information density** | **Hard `0x00` Scrub & Reclaim** (never baked into cold weights) | Outdated pre-correction values (`port 2224` superseded iterations), transient filler turns. |

---

## 6. Preserving Surgical Guarantees (`Correct` & `0x00 Forget`) Across Both Tiers

A signature advantage of `ROPE16C5` over context windows and monolithic fine-tuning is **deterministic surgical mutation** (multi-hop corrections and physical `0x00` erasure). A two-tier MoE cold-expert design preserves both guarantees without needing to retrain the whole model:

1. **Updating a Fact Inside a Cold Expert (`Cross-Tier Supersession`):**
   - Suppose `Project Falcon`'s port lives inside `ColdExpert_07.bin` on HDD, and the user says: *"Update Project Falcon's port to `9100`."*
   - The new fact writes immediately into **Tier 1** with epoch $t_{\text{new}} > t_{\text{expert\_07}}$, while `ColdExpert_07`'s manifest $D_7$ records an entity-level override bit for `Project Falcon / port`.
   - Even if `ColdExpert_07` is woken later for other `Project Falcon` context, the overridden cold anchor slot is masked at load time and Tier 1's `9100` wins deterministically.
2. **Cryptographic `0x00` Erasure (`Cross-Tier Hard Forget`):**
   - Because Tier 2 is modular (`100K` tokens per discrete `ColdExpert_m.bin` file rather than baked into Bonsai's `27B` base weights), forgetting a secret inside `ColdExpert_07`:
     1. **Synchronously (`< 1 ms`)** flips the Tombstone bit in $D_7$ and `0x00`-overwrites the matching literal anchor bytes inside `ColdExpert_07.bin` via `pwrite()`.
     2. **Asynchronously (Background Scrub)** re-distills `ColdExpert_07`'s `8 MiB` fast-weight adapter $\Delta W_7$ excluding the erased episode and overwrites the old `ColdExpert_07.bin` sectors with `0x00`.

---

## 7. Scaling Economics Projection (On `rtx3060-node` 12 GB RTX 3060 Hardware)

| Metric | Raw FP16 KV Cache | `ROPE16C5` (`v5.0` Single-Tier NVMe) | Proposed `RoPE-16 + Cold-MoE` (`v6.0` Two-Tier) |
| :--- | :---: | :---: | :---: |
| **Extra GPU VRAM Required** | OOM past `~32K` tokens | **`0 B`** (Streaming prefill) | **`<= 32 MiB`** (Fixed staging buffer for $k \le 2$ woken experts) |
| **Disk Footprint @ `1M` Tokens** | `~61.0 GiB` | `~10.2 GiB` | **`~10.2 GiB`** (All hot in Tier 1; Tier 2 not even needed yet) |
| **Disk Footprint @ `25M` Tokens** | `~1.52 TiB` | `~255.0 GiB` | **`~9.5 GiB` Tier-1 NVMe + `~4.1 GiB` Tier-2 Cold SSD/HDD (`13.6 GiB` total)** |
| **Disk Footprint @ `100M` Tokens** | `~6.10 TiB` | `~1.02 TiB` | **`~10.2 GiB` Tier-1 NVMe + `~17.0 GiB` Tier-2 Cold SSD/HDD (`27.2 GiB` total!)** |
| **Always-Resident System RAM Index** | N/A | `~9.5 GiB` @ `100M` tokens | **`~95 MiB` Tier-1 CSR + `~3.2 MiB` (`1,000` Cold Manifests) = `~98 MiB` total!** |
| **Cold Expert Wake Overhead** | N/A | `0 ms` | **`0 ms`** when Tier-1 hits; **`~5–35 ms`** SSD DMA when $k=1..2$ cold experts wake |
| **Standing Behavioral Rules** | Lost on eviction | Must match query lexical/semantic probe | **Auto-Pinned in Tier-1 Q1 Rule Bank** via `Freq × Cross-Topic Breadth` |

---

## 8. Implementation Boundary & Phased Future Roadmap

> **Explicit Non-Implementation Guardrail:** Per current testing discipline, **zero lines of `ROPE16C5` (`v5.0`) production code are modified for this blueprint right now.** `ROPE16C5` already holds `1.0M–1.22M` tokens at `100%` codebase/prose accuracy with `~2.62M` tokens of headroom on `rtx3060-node`, and completing standardized `v5.0` validation & staged release comes first.

When we eventually hit multi-million-token lifelong deployments (`v6.0`), rollout splits cleanly into three low-risk increments:
1. **Phase 6A — Passive Telemetry & Rule-Pinning Shadow Logger:** Record $F_{\text{EMA}}(c)$ (upper-layer attention-verified hit counts) and $H_{\text{topic}}(c)$ (cross-topic entropy) in the existing `128 B` CSR metadata reserve bytes, verifying offline that standing operational rules self-promote into Quadrant 1 without manual tagging.
2. **Phase 6B — Algebraic Cold Capsules (Super-Slots + Literal Vault + `3.2 KiB` Hot Manifest):** Build the zero-autograd CPU compactor (`ColdExpert_m.bin` + 16-medoid + Cuckoo-sketch manifest $D_m$) and test `5M -> 25M` token eviction/wake cycles on `rtx3060-node` using HDD/SSD cold directories.
3. **Phase 6C — Sparse Fast-Weight MoE Adapter Distillation ($\Delta W_m$):** Add local layer-wise ridge/TTT distillation into rank-32 parallel MoE sub-experts on upper synthesis blocks (`L19..L59`) for maximum `60×–150×` semantic compression across `100M+` lifetime tokens.
