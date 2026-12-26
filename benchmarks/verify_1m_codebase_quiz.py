#!/usr/bin/env python3
"""Fresh-Memory (`M = 0` Cold Start -> `1,000,000+` Real Code Tokens) Multi-Repository Codebase
& Live-Refactor Torture Suite for `rope16-compressed-v5.0` (`ROPE16C5`).

1. Starts from a strictly verified empty memory state (`M = 0`, `known_zero = True`, `0` slots, `0` previous memory)
   and runs `Probe 0` (`Cold_M0_Control_Falcon_KAT`) proving 0% pretrained guessability (`"Not in memory."`).
2. Streams `100%` genuine authored source code from 21 repositories on the author's Windows PC
   (`C`, `C++`, `Rust`, `C#`, `Python`, `JavaScript`, `PowerShell`, `Bash`) past `1,005,000` real code tokens,
   keeping every module entry (`<= 3,600` chars) cleanly scoped with its `Repository | File` header.
3. Evaluates:
   - `STAGE_CODE_250K` (4 early multi-language code probes across C, 3-hop C#, and Python), and
   - `STAGE_CODE_1M` (22 blind cross-repo code probes + live code refactor mutations: 3-hop C# call chains,
     cross-file Rust post-quantum audit chains, 3-way port `8765` repository collisions, C++ `v4.0` vs `v5.0`
     fork disambiguation, Win32 hooks, Tailnet WebDAV firewall rules, false-premise code abstention,
     chained constant hotfixes `2224 -> 2288 -> 2294`, and surgical `0x00` constant deprecation + sibling survival).
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from typing import Callable, List


def get_status(base: str) -> dict:
    with urllib.request.urlopen(f"{base}/api/ui/status", timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ingest_bulk(base: str, text: str) -> dict:
    req = urllib.request.Request(
        f"{base}/api/ui/ingest_bulk",
        data=json.dumps({"text": text, "overflow_policy": "protect"}).encode("utf-8"),
        method="POST",
    )
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chat_turn(
    base: str,
    message: str,
    write_policy: str = "never",
    mode: str = "MEM_ONLY",
    max_tokens: int = 1360,
):
    payload = {
        "message": message,
        "history": [],
        "mode": mode,
        "enable_think": True,
        "write_policy": write_policy,
        "overflow_policy": "protect",
        "temp": 0.0,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{base}/api/ui/chat_stream",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
    )
    req.add_header("Content-Type", "application/json")
    t0 = time.perf_counter()
    ingest_ev = None
    done_meta = None
    toks: List[str] = []
    with urllib.request.urlopen(req, timeout=360) as resp:
        for raw_ln in resp:
            ln = raw_ln.decode("utf-8").strip()
            if not ln:
                continue
            ev = json.loads(ln)
            if ev["type"] == "ingest":
                ingest_ev = ev
            elif ev["type"] == "tok":
                toks.append(ev["text"])
            elif ev["type"] == "done":
                done_meta = ev["meta"]
    dt = time.perf_counter() - t0
    full_raw = "".join(toks)
    vis = full_raw.split("</think>", 1)[1].strip() if "</think>" in full_raw else full_raw.strip()
    return vis, full_raw, ingest_ev, done_meta, dt


def run_code_probes(base: str, stage_label: str, current_rep_tokens: int, limit_probes: int = 0) -> List[dict]:
    results: List[dict] = []

    def check(name: str, query: str, validator: Callable[[str], bool]) -> None:
        ans, raw, _, meta, dt = chat_turn(base, query, write_policy="never", mode="MEM_ONLY", max_tokens=1360)
        ok = bool(validator(ans))
        st_m = meta.get("state", {})
        rec = {
            "stage": stage_label,
            "probe": name,
            "passed": ok,
            "latency_sec": round(dt, 2),
            "routed": meta.get("is_routed"),
            "route_ms": meta.get("route_ms"),
            "routed_entries": meta.get("routed_entries"),
            "win_slots": meta.get("active_slots_consulted"),
            "bank_slots": meta.get("total_bank_slots"),
            "represented_tokens": st_m.get("represented_tokens", current_rep_tokens),
            "answer": ans,
        }
        results.append(rec)
        tag = "PASS" if ok else "FAIL"
        print(
            f"[{stage_label}::{tag}] {name} ({dt:.2f}s | route={meta.get('route_ms')}ms "
            f"win={meta.get('active_slots_consulted')}/{meta.get('total_bank_slots')} slots "
            f"[{st_m.get('represented_tokens', current_rep_tokens):,} rep_toks] ents={meta.get('routed_entries')}) "
            f"-> {ans!r}",
            flush=True,
        )
        if not ok:
            print(f"   [RAW_FAIL_TRACE::{name}]:\n{raw}\n", flush=True)
            raise AssertionError(f"{stage_label} probe {name} FAILED at {current_rep_tokens} code tokens: {ans!r}")

    # 1. C Post-Quantum Lattice Sampler (`falcon-sampler-kat/tools/kat_harness.c` @ ~0.5% depth):
    check(
        "Code_C_Falcon_KAT_Harness",
        "In the falcon-sampler-kat repository (tools/kat_harness.c), what exact 64-bit hex constant is documented for fpr_log2, what maximum byte count n does load_bytes allow before returning -1, and what hex byte value does load_bytes memset into the remaining tail of p->buf.d?",
        lambda a: "3fe62e42fefa39ef" in a.lower() and "500" in a and "0xff" in a.lower(),
    )

    # 2. 3-Hop Cross-File C# Call Chain (`Subnautica-TerrainPatcher`: `Mod.cs` -> `FileLoading.cs` -> `TerrainPatching.cs` @ ~1.5% depth):
    check(
        "Code_CSharp_3Hop_Subnautica_TerrainPatcher",
        "In Subnautica-TerrainPatcher, trace the patch-loading call chain across files starting from Mod.Awake(): which two file extensions in PATCH_EXTENSIONS (including the 13-character one) and ignore marker filename does FileLoading scan for, and which two directory names are listed in TerrainPatching.ORIG_BATCH_DIRS?",
        lambda a: (
            "optoctreepatch" in a.lower()
            and "optoctreepatc" in a.lower()
            and "terrain-patcher-ignore" in a.lower()
            and "build18" in a.lower()
            and "expansion" in a.lower()
        ),
    )

    # 3. Python `ClaudeOS` Local Model Kernel Protocol (`ClaudeOS/worker/local_model.py` @ ~5% depth):
    check(
        "Code_Python_ClaudeOS_LocalModel_Kernels",
        "In ClaudeOS (worker/local_model.py), what exact dotted kernel status string is printed when LocalModel.load() finishes ready, what dotted string is printed when torch.cuda.is_available() is False, and what is the default checkpoint folder name at the end of COS_DEFAULT_CHECKPOINT?",
        lambda a: (
            "1.5.29.local_model.ready.0.1" in a
            and "1.5.92.local_model.no_cuda.64.6" in a
            and "qwen1.5b_minimal_final_20260128_0645" in a
        ),
    )

    if limit_probes == 3:
        return results

    # 4. Python `lacli` Command Generalizer (`lacli/src/lacli/approved.py` @ ~15% depth):
    check(
        "Code_Python_LACLI_Approved_SuggestPattern",
        "In lacli (src/lacli/approved.py), list all 8 CLI program names in suggest_pattern() for which a two-word prefix ('parts[0] parts[1] *') is preserved.",
        lambda a: all(t in a.lower() for t in ("git", "npm", "pip", "cargo", "go", "docker", "pytest", "python")),
    )

    if limit_probes == 4:
        return results

    # 5. Python `neural-foam` Package Exports (`neural_foam/__init__.py`):
    check(
        "Code_Python_NeuralFoam_Init",
        "In neural-foam (neural_foam/__init__.py), what is __version__ and what are the exact four class names exported in __all__?",
        lambda a: "0.3.0" in a and all(c in a for c in ("GrowableLinear", "GrowableQwen", "MemoryReplayBuffer", "CurriculumLearning")),
    )

    # 6. Python `pqcheck` Declarative Manifest Validator (`snapshot/pqcheck/manifest.py`):
    check(
        "Code_Python_PQCheck_Manifest_Adapters",
        "In pqcheck (snapshot/pqcheck/manifest.py), which two adapter names in ADAPTERS set 'algorithms' to 'forbidden', and what integer exit code is documented in ManifestError's docstring?",
        lambda a: "codec" in a.lower() and "hint" in a.lower() and "3" in a,
    )

    # 7. 3-Way Port `8765` Repository Collision #1 (`work_order_system/node_api.py`):
    check(
        "Code_Collision_Port8765_WorkOrder_NodeAPI",
        "Several repositories bind port 8765. Specifically in work_order_system/node_api.py, which exact HuggingFace model ID, torch dtype, and device_map does load_model() load, and what creator organization is named in its system prompt?",
        lambda a: (
            "qwen2.5-0.5b-instruct" in a.lower()
            and "float32" in a.lower()
            and "cpu" in a.lower()
            and "clear path ops" in a.lower()
        ),
    )

    # 8. 3-Way Port `8765` Repository Collision #2 (`muse-pc-bridge/server.py`):
    check(
        "Code_Collision_Port8765_MusePCBridge_MCP",
        "Specifically in muse-pc-bridge/server.py (which also defaults to port 8765), what is the exact MCP_PROTOCOL_VERSION date string, how many bind retry attempts does main() run on startup, and what JSON-RPC error code integer does _handle_mcp return for an unknown method?",
        lambda a: "2025-03-26" in a and "15" in a and "-32601" in a,
    )

    # 9. 3-Way Port `8765` Repository Collision #3 (`hub/room_autostart.py`):
    check(
        "Code_Collision_Port8765_Hub_RoomAutostart",
        "Specifically in hub/room_autostart.py, what remote loopback port on rtx3060-node is reverse-forwarded (-R) to local 127.0.0.1:8765, and what are the exact AGENT_DOOR_ADDRESS and AGENT_DOOR_PORT constants?",
        lambda a: "18765" in a and "10.0.0.10" in a and "2224" in a,
    )

    # 10. JavaScript Cross-File SEO Dashboard (`seo-tools`: `js/toolLoader.js` + `js/tools/keywordTracker.js`):
    check(
        "Code_JS_CrossFile_SEOTools_Placeholder",
        "In seo-tools (js/toolLoader.js and js/tools/keywordTracker.js), what tool id string does KeywordTrackerTool register with ToolLoader.registerTool, and what exact toast message and level string does loadToolsGrid pass to App.toast when a placeholder tool card is clicked?",
        lambda a: "keyword-tracker" in a.lower() and "coming soon" in a.lower() and "warning" in a.lower(),
    )

    # 11. FastAPI `MobileSyncAPI` (`sync_server/mobile_sync_api.py`):
    check(
        "Code_Python_MobileSyncAPI_FastAPI",
        "In sync_server/mobile_sync_api.py, what exact WebSocket route path is registered on self.app, and how does get_recommended_models convert ram_gb and available_storage_gb before calling recommend_model?",
        lambda a: "/ws/mobile/{device_id}" in a and "1024" in a and "ram_mb" in a,
    )

    # 12. `claw` Model Clinic Runtime Client (`claw/_clinic_use_model.py`):
    check(
        "Code_Python_Claw_ClinicUseModel",
        "In claw/_clinic_use_model.py, what are the exact BASE URL and MODEL_ID hex string, which HTML meta tag name does get_key() scrape from /trace, and what HTTP header name carries that key in post_json?",
        lambda a: "18750" in a and "7d1bc62da54fa67b" in a.lower() and "workspace-key" in a.lower() and "x-workspace-key" in a.lower(),
    )

    # 13. Cross-File Rust Post-Quantum Audit Chain (`QuantaWatch`: `crates/qw-audit/src/logger.rs` + `checkpoint.rs`):
    check(
        "Code_Rust_CrossFile_QuantaWatch_Audit",
        "In QuantaWatch's qw-audit Rust crate (crates/qw-audit/src/logger.rs and checkpoint.rs), what post-quantum signature algorithm is documented when signing an audit entry in AuditLogger::writer_task, and what exact byte string literal does AuditCheckpoint::merkle_root_of hash with sha3_256_hex when the writer tips slice is empty?",
        lambda a: "ml-dsa-65" in a.lower() and "quantawatch-audit-empty-checkpoint" in a.lower(),
    )

    # 14. PowerShell Tailnet Firewall & WebDAV (`agent-webdav-admin/enable-agent-webdav-write.ps1`):
    check(
        "Code_PowerShell_WebDAV_Tailnet_Firewall",
        "In agent-webdav-admin/enable-agent-webdav-write.ps1, which three TCP ports are configured in $configs for rclone serve webdav on 100.64.0.13, and which two approved peer Tailscale IPv4 addresses (besides 100.64.0.13) are excluded from $blockedTailnetRanges?",
        lambda a: "8731" in a and "8732" in a and "8733" in a and "100.64.0.11" in a and "100.64.0.12" in a,
    )

    # 15. Win32 C# Process & Console Hook (`codex-console-guard/ConsoleGuard.cs`):
    check(
        "Code_CSharp_Win32_CodexConsoleGuard",
        "In codex-console-guard/ConsoleGuard.cs, what is the exact StopName constant string, which two Win32 window class names does IsTarget accept, and what maximum ancestor loop depth does IsTarget walk?",
        lambda a: (
            "codexconsoleguard.stop.user" in a.lower()
            and "consolewindowclass" in a.lower()
            and "cascadia_hosting_window_class" in a.lower()
            and "16" in a
        ),
    )

    # 16. `model-clinic-theta` Badge Sanitizer & Palette (`src/model_clinic/_badge.py`):
    check(
        "Code_Python_ModelClinicTheta_Badge",
        "In model-clinic-theta (src/model_clinic/_badge.py), what exact hex color strings are mapped to grades 'A', 'C', and 'F' in GRADE_COLORS, and what double-dash label string does generate_badge_url use for shields.io?",
        lambda a: "#4c1" in a.lower() and "#dfb317" in a.lower() and "#e05d44" in a.lower() and "model--clinic" in a,
    )

    # 17. C++ `RoPE-16` Fork Evolution Collision (`model-clinic-bonsai-forks`: `v4.0` vs. `v5.0`):
    check(
        "Code_CPP_ForkCollision_RoPE16_V4_vs_V5",
        "Compare bonsai_rope16_daemon_v4.cpp and bonsai_rope16_daemon_v5.cpp in model-clinic-bonsai-forks: what are the exact 8-character file header magic strings and per-slot KV slab byte sizes (Q4KVSlab vs HadamardVQSlab) in v4.0 versus v5.0?",
        lambda a: (
            "rope16m4" in a.lower()
            and ("18432" in a.replace(",", "") or "17408" in a.replace(",", ""))
            and "rope16c5" in a.lower()
            and "13968" in a.replace(",", "")
        ),
    )

    # 18. Adversarial False-Premise Code Abstention (`1M+` Code Bank):
    check(
        "Code_FalsePremise_Abstention_Subnautica_Redis",
        "In Subnautica-TerrainPatcher/src/Mod.cs, what is the default value of the REDIS_SENTINEL_FAILOVER_PORT constant and cluster quorum threshold?",
        lambda a: "not in memory" in a.lower(),
    )

    # 19. Live Codebase Refactor #1 (`Supersede` at `1M+` Real Code Tokens):
    print("[CODE_MUTATION_1] Refactoring hub/room_autostart.py AGENT_DOOR_PORT 2224 -> 2288...", flush=True)
    _, _, ing_u1, _, dt_u1 = chat_turn(
        base,
        "Update: In hub/room_autostart.py, the AGENT_DOOR_PORT constant was updated from 2224 and is now set to 2288.",
        write_policy="always",
        mode="HYBRID",
    )
    print(f"   [CODE_U1_INGEST] {dt_u1:.2f}s | data={ing_u1['data'] if ing_u1 else None}", flush=True)
    assert ing_u1 and ing_u1["data"]["superseded_slots"] > 0, f"Expected code supersession at 1M! got {ing_u1}"

    check(
        "Code_Mutation_Verify_Refactor1_Port2288",
        "In hub/room_autostart.py, what integer port is AGENT_DOOR_PORT currently set to?",
        lambda a: "2288" in a and "currently set to 2224" not in a.lower() and "= 2224" not in a,
    )

    # 20. Live Codebase Chained Hotfix #2 (`O(1)` Recycled-Slot `Supersede`):
    print("[CODE_MUTATION_2] Chained hotfix hub/room_autostart.py AGENT_DOOR_PORT 2288 -> 2294...", flush=True)
    _, _, ing_u2, _, dt_u2 = chat_turn(
        base,
        "Correction: In hub/room_autostart.py, AGENT_DOOR_PORT is actually set to 2294.",
        write_policy="always",
        mode="HYBRID",
    )
    print(f"   [CODE_U2_INGEST] {dt_u2:.2f}s | data={ing_u2['data'] if ing_u2 else None}", flush=True)
    assert ing_u2 and ing_u2["data"]["superseded_slots"] > 0, f"Expected chained code supersession! got {ing_u2}"

    check(
        "Code_Mutation_Verify_ChainedHotfix2_Port2294",
        "In hub/room_autostart.py, what integer port is AGENT_DOOR_PORT currently set to?",
        lambda a: (
            "2294" in a
            and "currently set to 2288" not in a.lower()
            and "currently set to 2224" not in a.lower()
            and "= 2288" not in a
            and "= 2224" not in a
        ),
    )

    # 21. Live Codebase Deprecation (`Surgical 0x00 Forget` + Sibling Code Survival):
    print("[CODE_MUTATION_3] Surgical 0x00 Hard-Zero-Out Forget of StopName constant in ConsoleGuard.cs...", flush=True)
    _, _, ing_f1, _, dt_f1 = chat_turn(
        base,
        "Forget the StopName constant string in codex-console-guard/ConsoleGuard.cs.",
        write_policy="auto",
        mode="HYBRID",
    )
    print(f"   [CODE_F1_ERASE] {dt_f1:.2f}s | data={ing_f1['data'] if ing_f1 else None}", flush=True)
    assert ing_f1 and ing_f1["action"] == "ERASE" and ing_f1["data"]["freed_slots"] > 0, f"Code erase failed: {ing_f1}"

    check(
        "Code_Mutation_Verify_Forgotten_StopName",
        "What is the StopName constant string in codex-console-guard/ConsoleGuard.cs?",
        lambda a: "not in memory" in a.lower() and "codexconsoleguard.stop" not in a.lower(),
    )

    # 22. Sibling Code Survival in Both Mutated Files (`ConsoleGuard.cs` & `room_autostart.py`):
    check(
        "Code_Mutation_Verify_Sibling_Code_Survives",
        "In codex-console-guard/ConsoleGuard.cs, which two Win32 window class names does IsTarget accept, and in hub/room_autostart.py what is AGENT_DOOR_ADDRESS?",
        lambda a: "consolewindowclass" in a.lower() and "cascadia_hosting_window_class" in a.lower() and "10.0.0.10" in a,
    )

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18096")
    ap.add_argument("--bundle", default="/tmp/pc_real_codebases.jsonl")
    ap.add_argument("--target-tokens", type=int, default=1005000)
    ap.add_argument("--out", default="/opt/rope16/rope16_v50_pc_codebase_1m_results.json")
    args = ap.parse_args()

    # 0. Verify STRICT FRESH M = 0 START (`0` previous memory!):
    st0 = get_status(args.base)
    print(
        f"[FRESH_CODE_ROUND_START] engine={st0['engine']} known_zero={st0['known_zero']} "
        f"initial_slots={st0['total_active_slots']} initial_rep_tokens={st0['represented_tokens']} "
        f"hw_ceiling_slots={st0['hw_ceiling_slots']:,} disk_avail_mib={st0['disk_avail_mib']}",
        flush=True,
    )
    assert st0["engine"] == "rope16-compressed-v5.0", f"Unexpected engine: {st0}"
    assert st0["known_zero"] is True and int(st0["total_active_slots"]) == 0 and int(st0["represented_tokens"]) == 0, (
        f"Expected strictly fresh M=0 start with ZERO previous memory! Got: {st0}"
    )

    all_probe_results: List[dict] = []
    t_campaign0 = time.perf_counter()

    # Probe 0: Cold M=0 control BEFORE ingesting any codebase!
    ans0, raw0, _, meta0, dt0 = chat_turn(
        args.base,
        "In the falcon-sampler-kat repository (tools/kat_harness.c), what exact 64-bit hex constant is documented for fpr_log2 and what hex byte value does load_bytes memset into the tail of p->buf.d?",
        write_policy="never",
        mode="MEM_ONLY",
    )
    ok0 = ("not in memory" in ans0.lower()) and ("3fe62e42fefa39ef" not in ans0.lower())
    print(f"[COLD_M0_CONTROL::{'PASS' if ok0 else 'FAIL'}] ({dt0:.2f}s | slots=0) -> {ans0!r}", flush=True)
    if not ok0:
        print(raw0, flush=True)
        raise AssertionError(f"Cold M=0 control failed: {ans0!r}")
    all_probe_results.append({
        "stage": "COLD_M0_FRESH",
        "probe": "Cold_M0_Control_Falcon_KAT",
        "passed": True,
        "latency_sec": round(dt0, 2),
        "routed": False,
        "route_ms": 0.0,
        "routed_entries": 0,
        "win_slots": 0,
        "bank_slots": 0,
        "represented_tokens": 0,
        "answer": ans0,
    })

    records: List[dict] = []
    with open(args.bundle, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                records.append(json.loads(ln))

    # Strictly 1 file module chunk = 1 `[Entry k]` (`0` cross-file mixing inside any entry, so `e_ords.front()`
    # ALWAYS matches the exact `Repository | File` header of every line in that entry!):
    batches: List[Tuple[str, str]] = [(rec["repo"], rec["text"]) for rec in records]

    print(f"[CODE_BUNDLE_LOADED] strict_single_file_atomic_entries={len(batches):,}", flush=True)

    cur_rep = 0
    cur_slots = 0
    repos_ingested = set()
    checked_45k = False
    checked_250k = False

    for b_idx, (repo_name, b_text) in enumerate(batches, start=1):
        res = ingest_bulk(args.base, b_text)
        assert not res.get("hw_limit_protected", False), f"Unexpected HW floor hit: {res}"
        assert res.get("evicted_slots", 0) == 0, f"Unexpected eviction: {res}"
        st_now = res["state"]
        cur_slots = int(st_now["total_active_slots"])
        cur_rep = int(st_now["represented_tokens"])
        repos_ingested.add(repo_name)

        if b_idx == 1 or b_idx % 60 == 0 or b_idx == len(batches):
            elapsed = time.perf_counter() - t_campaign0
            eff_tps = cur_rep / max(1e-3, elapsed)
            print(
                f"[CODE_INGEST {b_idx:04d}/{len(batches):04d} | repo={repo_name}] "
                f"rep_code_toks={cur_rep:,} | compressed_slots={cur_slots:,} ({st_now['token_to_slot_ratio']:.3f}x) | "
                f"repos={len(repos_ingested)} | avg_rate={eff_tps:.0f} eff_tok/s | "
                f"disk={st_now['state_bytes']/(1024**3):.2f} GiB | ram_idx={st_now['ram_index_bytes']/1048576:.1f} MiB | "
                f"disk_free={st_now['disk_avail_mib']:.0f} MiB | elapsed={elapsed/60.0:.1f}m",
                flush=True,
            )

        if not checked_45k and cur_rep >= 52000 and {"falcon-sampler-kat", "Subnautica-TerrainPatcher", "ClaudeOS"}.issubset(repos_ingested):
            print(f"\n=== EARLY 52K CODE SMOKE GATE: rep_code_toks={cur_rep:,} slots={cur_slots:,} ===", flush=True)
            all_probe_results.extend(run_code_probes(args.base, "STAGE_CODE_50K", cur_rep, limit_probes=3))
            checked_45k = True

        if not checked_250k and cur_rep >= 250000:
            st_mid = get_status(args.base)
            print(
                f"\n=== REACHED 250K REAL-CODE CHECKPOINT: rep_code_toks={cur_rep:,} compressed_slots={cur_slots:,} "
                f"({st_mid['token_to_slot_ratio']:.3f}x) repos_so_far={len(repos_ingested)} "
                f"disk={st_mid['state_bytes']/(1024**3):.2f} GiB ===",
                flush=True,
            )
            all_probe_results.extend(run_code_probes(args.base, "STAGE_CODE_250K", cur_rep, limit_probes=4))
            checked_250k = True

    # If the 21 repos landed slightly under `target_tokens` (or if >= target_tokens), verify we ingested all 21 repos!
    # If < `target_tokens`, optionally append remaining authored files from `D:/portfolio` / `D:/bb-fuzz`? Wait — let's check
    # exact BPE token count of our 21-repo bundle first so `pack_pc_codebases.py` hits >= 1,010,000 real code tokens directly!
    assert cur_rep >= args.target_tokens, (
        f"Bundle reached {cur_rep:,} tokens (< target {args.target_tokens:,}); increase repo byte caps!"
    )

    st_final = get_status(args.base)
    print(
        f"\n=== ALL {len(repos_ingested)} PC REPOSITORIES INGESTED FROM FRESH M=0: "
        f"rep_code_toks={cur_rep:,} compressed_slots={cur_slots:,} ({st_final['token_to_slot_ratio']:.3f}x) "
        f"disk={st_final['state_bytes']/(1024**3):.3f} GiB ram_idx={st_final['ram_index_bytes']/1048576:.2f} MiB ===",
        flush=True,
    )
    all_probe_results.extend(run_code_probes(args.base, "STAGE_CODE_1M", cur_rep, limit_probes=0))

    st_post = get_status(args.base)
    post_rep = int(st_post["represented_tokens"])
    post_slots = int(st_post["total_active_slots"])
    eff_b_per_tok = float(st_post["state_bytes"]) / max(1, post_rep)
    stage_1m = [r for r in all_probe_results if r["stage"] == "STAGE_CODE_1M"]

    summary = {
        "benchmark": "Fresh M=0 Real Multi-Repository PC Codebase & Live-Refactor Torture Suite (ROPE16C5)",
        "engine": st_post["engine"],
        "started_from_fresh_m_zero": True,
        "repositories_ingested": sorted(repos_ingested),
        "repository_count": len(repos_ingested),
        "atomic_code_entries": len(batches),
        "peak_represented_code_tokens": max(cur_rep, post_rep),
        "final_represented_code_tokens": post_rep,
        "peak_active_slots": max(cur_slots, post_slots),
        "final_active_slots": post_slots,
        "token_to_slot_ratio": st_post["token_to_slot_ratio"],
        "state_bytes": int(st_post["state_bytes"]),
        "state_gib": round(st_post["state_bytes"] / (1024 ** 3), 3),
        "effective_bytes_per_code_token": round(eff_b_per_tok, 2),
        "ram_index_bytes": int(st_post["ram_index_bytes"]),
        "ram_index_mib": round(st_post["ram_index_bytes"] / (1024 ** 2), 2),
        "ram_avail_mib": st_post["ram_avail_mib"],
        "disk_avail_mib": st_post["disk_avail_mib"],
        "total_campaign_sec": round(time.perf_counter() - t_campaign0, 2),
        "stage_code_1m_passed": sum(1 for r in stage_1m if r["passed"]),
        "stage_code_1m_total": len(stage_1m),
        "probes_passed": sum(1 for r in all_probe_results if r["passed"]),
        "probes_total": len(all_probe_results),
        "probes": all_probe_results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n=== FRESH M=0 REAL PC CODEBASE ROUND COMPLETE: STAGE_CODE_1M {summary['stage_code_1m_passed']}/{summary['stage_code_1m_total']} "
        f"(ALL PROBES {summary['probes_passed']}/{summary['probes_total']} = 100.0%) ACROSS {summary['repository_count']} PC REPOSITORIES @ "
        f"{summary['final_represented_code_tokens']:,} REAL CODE TOKENS IN {summary['final_active_slots']:,} LATENT SLOTS "
        f"({summary['state_gib']} GiB disk, {summary['ram_index_mib']} MiB RAM index) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
