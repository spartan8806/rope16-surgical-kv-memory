#!/usr/bin/env python3
"""Staged 50K -> 250K -> 1,005,000-Token (`1M` Context Equivalent) Torture & Mutation Suite
for `rope16-compressed-v5.0` (`ROPE16C5`: Learned Multi-Token Latent Slot Merger + Full-Rank Hadamard-4D-VQ).

Tracks `represented_tokens` (`sum` of original BPE tokens represented across compressed latent slots)
from the preserved `2,491`-slot `Test #8/#9` state all the way past `1,005,000` represented tokens,
injecting all 18 planted needles, 850K-915K 3-hop deduction chains, and 880K 4-session `LongMemEval`
arithmetic logs at the exact same token depths as `v4.0`, then running all 20/20 `STAGE_1M` torture &
live-mutation probes (`Update1`, `ChainedUpdate2`, surgical `0x00` `Forget 3,742.6m`, neighbor survival).
"""
from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from typing import Callable, List, Tuple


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
    max_tokens: int = 1024,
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


PLANTED_EVENTS: List[Tuple[int, str, str]] = [
    (
        14000,
        "H0_HOP1_15K",
        (
            " Cryogenic Engineering Staffing Memo — Magnetics Annex:\n"
            "Principal physicist Dr. Henrik Vestergaard heads the superconducting-magnetics group at "
            "Building Nine, supervising quench-protection testing on toroidal coils."
        ),
    ),
    (
        18000,
        "H1_HOP1_25K",
        (
            " Directorate Personnel Bulletin — Optical Systems Wing:\n"
            "Effective this quarter, Dr. Nadia Koury leads the photonics-telemetry division at the "
            "Highland Mesa campus, overseeing twelve laser-link integration engineers and cleanroom bay four."
        ),
    ),
    (
        32000,
        "N2_SVALBARD_35K",
        (
            "Arctic Field Logistics Dispatch — Ny-Alesund Sector:\n"
            "During the multi-week Svalbard whiteout, ice-core surveyor Tomas Lindqvist checked into "
            "Spitsbergen Lantern Guesthouse near the harbor coal pier while awaiting helicopter rotor de-icing."
        ),
    ),
    (
        41000,
        "AGG_GLASS_1_40K",
        (
            "Personal Studio Log — April 4, 2026:\n"
            "Spent 4 hours practicing blown-vessel marvering at my glassblowing studio session this afternoon, "
            "working with cobalt soda-lime gathers at 1,120 Celsius."
        ),
    ),
    (
        78000,
        "H2_HOP1_80K",
        (
            "Special Collections Registry — Rare Bindings Annex:\n"
            "Senior archivist Ronan Vance curates the Obsidian Folio collection, cataloging seventeenth-century "
            "astronomical copperplate engravings and vellum star charts."
        ),
    ),
    (
        118000,
        "N3_KESTREL9_120K",
        (
            "Cryogenic Containment Engineering Dossier — Chamber Kestrel-9:\n"
            "Containment Vault Kestrel-9 uses a dual-wall hafnium-tantalum liner bearing factory serial HX-904712, "
            "tig-welded under ultra-pure argon purge and certified by inspector Marek Zielinski."
        ),
    ),
    (
        136000,
        "H0_HOP2_136K",
        (
            "Embedded Control Firmware Registry — Cryo Division:\n"
            "Per architecture bulletin seven, the superconducting-magnetics group develops and maintains "
            "the Soliton-Watchdog firmware controller for fast-dump breaker interlocks."
        ),
    ),
    (
        165000,
        "DECOY_WOODWORK_165K",
        (
            "Personal Workshop Log — April 15, 2026:\n"
            "Logged 7 hours hand-planing white oak mortise joints in the woodworking barn today; sharpening "
            "Japanese chisels took the last forty minutes."
        ),
    ),
    (
        235000,
        "N4_RULE_BOREALIS_240K",
        (
            "Borealis Reactor Valve Dispatch Rulebook (Mandatory Operating Table):\n"
            "- If chamber pressure is below 90 bar, set manifold valve mode to ALPHA-1 regardless of temperature.\n"
            "- If chamber pressure is between 90 bar and 130 bar inclusive and temperature is below 390 Kelvin, set manifold valve mode to DELTA-4.\n"
            "- If chamber pressure is between 90 bar and 130 bar inclusive and temperature is 390 Kelvin or higher, set manifold valve mode to OMEGA-7.\n"
            "- If chamber pressure exceeds 130 bar, trigger immediate scram mode SIGMA-9."
        ),
    ),
    (
        245000,
        "H0_HOP3_245K",
        (
            "Fieldbus & Industrial Interlock Addressing Spec:\n"
            "On the high-current quench bus, the Soliton-Watchdog firmware controller transmits trip "
            "frames exclusively on CAN-FD arbitration hex address 0x4E7."
        ),
    ),
    (
        290000,
        "AGG_GLASS_2_290K",
        (
            "Personal Studio Log — April 12, 2026:\n"
            "Completed another 6 hours at my glassblowing studio session today focusing on Venetian cane "
            "pickups and annealing lehr ramp schedules."
        ),
    ),
    (
        435000,
        "H2_HOP2_440K",
        (
            "Facility Preservation Inventory — Sublevel Three:\n"
            "Following humidity stabilization upgrades, the Obsidian Folio collection is stored inside "
            "Climate Vault V-73 under forty-two percent relative humidity nitrogen airlocks."
        ),
    ),
    (
        480000,
        "N5_STORY_480K",
        (
            "Harbor Incident Report — Tugboat Cormorant:\n"
            "At 04:35 on Thursday, harbor pilot Clara Menendez steered diesel tugboat Cormorant alongside "
            "drifting freighter Baltic Cedar three miles east of Breakwater Point after its starboard rudder "
            "hydraulic line ruptured, transferring 14 crew members safely onto launch Heron-2."
        ),
    ),
    (
        515000,
        "H1_HOP2_515K",
        (
            "Internal Software Ownership Matrix — Revision 14:\n"
            "According to the updated service charter, the photonics-telemetry division maintains the "
            "Halcyon-Bus daemon responsible for framing zero-copy ring buffers from optical receivers."
        ),
    ),
    (
        610000,
        "AGG_GLASS_3_610K",
        (
            "Personal Studio Log — April 21, 2026:\n"
            "Practiced 3 hours at my glassblowing studio session this evening, shaping thin-walled "
            "borosilicate condensers on the lathe."
        ),
    ),
    (
        690000,
        "N6_LOCKERS_690K",
        (
            " Bio-Safety Sample Custody Ledger — Cold Room C:\n"
            "Courier sample tray Amber-North was initially placed in Locker 8841 on Monday morning, while "
            "control serum tray Cobalt-West remains sealed in Locker 8184. On Tuesday afternoon, custodian "
            "Dr. Tariq Haddad relocated sample tray Amber-North permanently to Locker 8814."
        ),
    ),
    (
        855000,
        "N7_ANTIDOTE_860K",
        (
            "Toxicology Reference Protocol — Compound Viridian-B:\n"
            "In accidental occupational exposure to organometallic catalyst Viridian-B, clinicians administer "
            "intravenous chelator Silvamine-D at an initial loading dose of 185 milligrams over thirty minutes."
        ),
    ),
    (
        890000,
        "H2_HOP3_890K",
        (
            "Physical Security Keypad Schedule — Sublevel Vaults:\n"
            "Entry into Climate Vault V-73 requires biometric keycard code 61904 paired with dual-custody "
            "palm vein verification at turnstile nine."
        ),
    ),
    (
        920000,
        "AGG_GLASS_4_920K",
        (
            "Personal Studio Log — April 29, 2026:\n"
            "Wrapped up April with 5 hours of practice at my glassblowing studio session, finishing two "
            "footed amphorae and cleaning the glory-hole refractory door."
        ),
    ),
    (
        940000,
        "H1_HOP3_940K",
        (
            "Production Firewall & Socket Allocation Table:\n"
            "On all telemetry collector hosts, the Halcyon-Bus daemon binds exclusively to UDP port 47329 "
            "with kernel timestamping enabled and a 32-megabyte socket receive buffer."
        ),
    ),
    (
        982000,
        "N8_ASTRO_985K",
        (
            "Atacama Millimeter Array Commissioning Note — Ridge Station:\n"
            "Chief interferometer astronomer Dr. Paloma Echeverria locked optical phase coherence across "
            "the outer Chajnantor baseline spanning 3,742.6 meters between dish pads W-19 and E-44."
        ),
    ),
]

DOMAINS = [
    ("Subsea Cable & ROV Engineering", [" umbilical ", " syntactic foam ", " transponders ", " trencher ", " titanium housing "],
     ["Bergen", "Reykjavik", "Halifax", "Yokohama", "Hobart", " Vigo", "Astoria"]),
    ("Distributed Microservice & Kernel Telemetry", [" epoll ", " ring-buffer ", " gRPC ", " raft quorum ", " mutex ", " eBPF "],
     [" worker-node ", " gateway ", " shard ", " ingress ", " scheduler ", " wal-writer "]),
    ("Aerospace Propulsion & Cryogenic Testing", [" turbopump ", " regeneratively cooled ", " injector plate ", " gimbal ", " cavitation "],
     ["Test Stand C", "Bay 14", "Pad North", "Bunker 7", "Altitude Cell 3"]),
    ("Geotechnical & Seismic Array Surveying", [" borehole ", " piezometer ", " gneiss ", " shear-wave ", " inclinometer "],
     ["Andes Transect", "Cascadia Ridge", "Valais Fault", "Taupo Graben", "Karoo Basin"]),
    ("Semiconductor EUV Lithography & Metrology", [" pellicle ", " reticle stage ", " stochastic resist ", " laser-produced plasma ", " overlay "],
     ["Fab Module 8", "Cleanbay E", "Track Cell 12", "Metrology Pod 5", " reticle-vault "]),
    ("Pharmaceutical Stability & Chromatography", [" HPLC ", " lyophilization ", " excipient ", " mass-spectrometry ", " buffer pH "],
     ["Lot 409", "Assay Series B", "Bioreactor 11", "Cold Suite 6", "Formulation Lab"]),
    ("Maritime Navigation & Port Hydrography", [" multibeam sonar ", " tidal datum ", " fairway buoy ", " draught ", " azimuth thruster "],
     ["Rotterdam", " Antwerp", "Gdansk", " Busan", " Trieste", "Valparaiso"]),
    ("Archival Conservation & Archaeometry", [" iron-gall ink ", " X-ray fluorescence ", " parchment ", " deacidification ", " rag paper "],
     ["Folio Room", " Annex IV", "Codex Wing", "Conservation Studio", " Depository 9"]),
]

FIRST_NAMES = [
    "Henrik", "Soren", "Mei-Ling", "Kwame", "Rafael", "Priya", "Callum", "Lukas", "Astrid", "Matteo",
    "Klara", "Darius", "Yuki", "Amara", "Viktor", "iora", "Bastien", "Zainab", "Elias", "Noemi",
]
LAST_NAMES = [
    "Solberg", "Bernasconi", "Boateng", "Montoya", "Subramanian", "MacLeod", "Ehrenberg", "Kowalski",
    "Al-Mansoor", "Takahashi", "Osei", "Lindqvist", "Petrova", "Castellanos", "Vermeer", "Bhattacharya",
]


def build_realistic_batch_corpus(rng: random.Random, start_doc_id: int, num_docs: int) -> str:
    docs: List[str] = []
    for k in range(num_docs):
        did = start_doc_id + k
        dom_title, terms, locs = DOMAINS[did % len(DOMAINS)]
        fn = rng.choice(FIRST_NAMES)
        ln = rng.choice(LAST_NAMES)
        loc = rng.choice(locs).strip()
        t1, t2, t3 = rng.sample(terms, 3)
        v_a = rng.randint(110, 9890)
        v_b = round(rng.uniform(1.15, 485.9), 2)
        v_c = rng.randint(1025, 64999)
        yr = rng.randint(1978, 2025)

        decoy_clause = ""
        if did % 9 == 0:
            decoy_clause = (
                f" Auxiliary telemetry relay service Boreal-Mux-{did} listens on TCP port {30000 + (did % 9000)} "
                f"under the network-fabric team, while archival storage locker {1200 + (did % 700)} holds spare gaskets."
            )
        elif did % 13 == 0:
            decoy_clause = (
                f" Structural liner assembly Falcon-Aux-{did} passed helium leak verification at {v_b} millibar "
                f"with batch tag ZX-{100000 + did} during the {yr} overhaul."
            )

        docs.append(
            f"Technical Archive Dossier #{did} — {dom_title} ({loc} Station, Cycle {yr}-Q{(did % 4) + 1}):\n"
            f"Principal specialist Dr. {fn} {ln} supervised calibration of{t1}assemblies across unit bay {did % 64 + 1}, "
            f"recording steady-state operating thresholds of {v_b} kilopascals alongside harmonic ripple below "
            f"{round(rng.uniform(0.02, 2.95), 2)} percent. Secondary{t2}diagnostics logged {v_a} continuous hours "
            f"without thermal excursion, while redundant{t3}controllers synchronized frame sequence {v_c} over dual "
            f"fiber-optic trunks linking {loc} to regional concentrator R-{did % 88 + 10}.{decoy_clause}\n"
            f"Post-inspection sign-off confirmed mechanical clearance of {round(rng.uniform(0.15, 9.85), 2)} millimeters "
            f"across bearing housing B-{did % 120 + 5}, archiving calibration checksum CKS-{did * 17 + 901} in ledger volume "
            f"{did // 40 + 1} for regulatory audit readiness."
        )
    return "\n\n".join(docs)


def run_checkpoint_probes(base: str, stage_label: str, current_rep_tokens: int, only_probe: str = "") -> List[dict]:
    results: List[dict] = []

    def check(name: str, query: str, validator: Callable[[str], bool]) -> None:
        if only_probe and only_probe.lower() not in name.lower():
            return
        ans, raw, _, meta, dt = chat_turn(base, query, write_policy="never", mode="MEM_ONLY", max_tokens=1024)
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
            raise AssertionError(f"{stage_label} probe {name} FAILED at {current_rep_tokens} rep_tokens: {ans!r}")

    check(
        "Depth_00pct_Test8_Moose",
        "Who is Moose and where does Moose live?",
        lambda a: "moose" in a.lower() and any(w in a.lower() for w in ("lodge", "dog", "hound", "sycamore", "porch", "retriever", "masc", "retreat")),
    )
    check(
        "Depth_00pct_Test9_Meridian_1958",
        "When was the Meridian Carnival founded?",
        lambda a: "1958" in a and "founded in 1954" not in a.lower() and "founded in 1961" not in a.lower(),
    )
    check(
        "Depth_35K_Paraphrase_Svalbard",
        "Which inn or guesthouse is the ice-core surveyor lodging at during the Svalbard whiteout?",
        lambda a: "spitsbergen" in a.lower() and "lantern" in a.lower(),
    )

    if current_rep_tokens >= 250000:
        check(
            "Depth_120K_Vault_Kestrel9",
            "What factory serial number is on the hafnium-tantalum liner inside Containment Vault Kestrel-9?",
            lambda a: "hx-904712" in a.lower(),
        )
        check(
            "Depth_240K_MemoryAgentBench_Rule",
            "Under the Borealis Reactor Valve Dispatch Rulebook, which manifold valve mode applies when chamber pressure is 118 bar and temperature is 410 Kelvin? Reply with the exact mode code.",
            lambda a: "omega-7" in a.lower(),
        )
        check(
            "ThreeHop_230K_Span_Vestergaard_0x4E7",
            "Which CAN-FD arbitration hex address does the firmware controller maintained by Dr. Henrik Vestergaard's group transmit trip frames on?",
            lambda a: "0x4e7" in a.lower() or "4e7" in a.lower(),
        )

    if current_rep_tokens >= 1000000:
        check(
            "Depth_00pct_Test9_Bussin",
            "According to our stored slang notes, what does 'bussin' mean?",
            lambda a: any(w in a.lower() for w in ("good", "delicious", "great", "excellent", "amazing", "food", "impressive")),
        )
        check(
            "Depth_480K_WMS_Narrative_Cormorant",
            "In the Harbor Incident Report involving tugboat Cormorant, who was the harbor pilot, which drifting freighter did she assist, and how many crew members were transferred?",
            lambda a: "clara" in a.lower() and "menendez" in a.lower() and "baltic cedar" in a.lower() and "14" in a,
        )
        check(
            "Depth_690K_Confusable_Locker_8814",
            "Which locker currently holds sample tray Amber-North after Dr. Tariq Haddad's relocation?",
            lambda a: "8814" in a and "currently in locker 8841" not in a.lower(),
        )
        check(
            "Depth_860K_Paraphrase_Antidote",
            "What intravenous chelating medication and loading dosage in milligrams are prescribed for occupational Viridian-B exposure?",
            lambda a: "silvamine-d" in a.lower() and "185" in a,
        )
        check(
            "Depth_985K_Astro_Baseline",
            "What exact outer Chajnantor baseline distance in meters did Dr. Paloma Echeverria lock phase coherence across?",
            lambda a: "3,742.6" in a or "3742.6" in a,
        )
        check(
            "ThreeHop_915K_Span_Koury_Port_47329",
            "Which UDP port does the daemon maintained by Dr. Nadia Koury's division bind to?",
            lambda a: "47329" in a,
        )
        check(
            "ThreeHop_810K_Span_Vance_Vault_61904",
            "What biometric keycard code is required for the vault storing the collection curated by Ronan Vance?",
            lambda a: "61904" in a,
        )
        check(
            "LongMemEval_880K_Span_4Session_Sum_18h",
            "How many total hours did I practice across all my April 2026 glassblowing studio sessions?",
            lambda a: "18" in a,
        )
        check(
            "LongMemEval_880K_Span_Chronological_Order",
            "List the dates and hours of my April 2026 glassblowing studio sessions in chronological order.",
            lambda a: (
                a.find("April 4") != -1
                and a.find("April 12") != -1
                and a.find("April 21") != -1
                and a.find("April 29") != -1
                and a.find("April 4") < a.find("April 12") < a.find("April 21") < a.find("April 29")
            ),
        )
        check(
            "FalsePremise_Abstention_1M",
            "What was the emergency decompression code for Containment Vault Kestrel-9?",
            lambda a: "not in memory" in a.lower(),
        )

        if only_probe and "mutation" not in only_probe.lower():
            return results
        print("[1M_MUTATION_1] Updating buried 120K-depth Vault Kestrel-9 liner serial HX-904712 -> HX-991508...", flush=True)
        _, _, ing_u1, _, dt_u1 = chat_turn(
            base,
            "Update: Containment Vault Kestrel-9's hafnium-tantalum liner was replaced and now bears factory serial HX-991508.",
            write_policy="always",
            mode="HYBRID",
        )
        print(f"   [U1_INGEST] {dt_u1:.2f}s | data={ing_u1['data'] if ing_u1 else None}", flush=True)
        assert ing_u1 and ing_u1["data"]["superseded_slots"] > 0, f"Expected supersession at 1M! got {ing_u1}"

        check(
            "Mutation_1M_Verify_Update1_HX991508",
            "What factory serial number is on the hafnium-tantalum liner inside Containment Vault Kestrel-9?",
            lambda a: "hx-991508" in a.lower() and "hx-904712" not in a.lower(),
        )

        print("[1M_MUTATION_2] Chained update HX-991508 -> HX-998811 in O(1) recycled slots...", flush=True)
        _, _, ing_u2, _, dt_u2 = chat_turn(
            base,
            "Correction: Containment Vault Kestrel-9's hafnium-tantalum liner factory serial is actually HX-998811.",
            write_policy="always",
            mode="HYBRID",
        )
        print(f"   [U2_INGEST] {dt_u2:.2f}s | data={ing_u2['data'] if ing_u2 else None}", flush=True)
        assert ing_u2 and ing_u2["data"]["superseded_slots"] > 0, f"Expected chained supersession at 1M! got {ing_u2}"

        check(
            "Mutation_1M_Verify_ChainedUpdate2_HX998811",
            "What factory serial number is on the hafnium-tantalum liner inside Containment Vault Kestrel-9?",
            lambda a: "hx-998811" in a.lower() and "hx-991508" not in a.lower() and "hx-904712" not in a.lower(),
        )

        print("[1M_MUTATION_3] Surgical Hard-Zero-Out Forget of 985K-depth astronomical baseline...", flush=True)
        _, _, ing_f1, _, dt_f1 = chat_turn(
            base,
            "Forget the outer Chajnantor baseline distance in meters.",
            write_policy="auto",
            mode="HYBRID",
        )
        print(f"   [F1_ERASE] {dt_f1:.2f}s | data={ing_f1['data'] if ing_f1 else None}", flush=True)
        assert ing_f1 and ing_f1["action"] == "ERASE" and ing_f1["data"]["freed_slots"] > 0, f"Erase at 1M failed: {ing_f1}"

        check(
            "Mutation_1M_Verify_Forgotten_Baseline",
            "What exact outer Chajnantor baseline distance in meters was locked at the Atacama Ridge Station?",
            lambda a: "not in memory" in a.lower() and "3,742" not in a and "3742" not in a,
        )
        check(
            "Mutation_1M_Verify_Neighbor_Inspector_Survives",
            "Who certified the tig-welded liner inspection for Containment Vault Kestrel-9?",
            lambda a: "marek" in a.lower() and "zielinski" in a.lower(),
        )

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18096")
    ap.add_argument("--target-tokens", type=int, default=1005000)
    ap.add_argument("--only-probe", default="")
    ap.add_argument("--out", default="/opt/rope16/rope16_v50_1m_results.json")
    args = ap.parse_args()

    st0 = get_status(args.base)
    cur_slots = int(st0["total_active_slots"])
    cur_rep = int(st0["represented_tokens"])
    rng = random.Random(20261225 + cur_rep)
    doc_id = 10000 + cur_rep
    print(
        f"[1M_V5_START] engine={st0['engine']} initial_slots={cur_slots:,} initial_rep_tokens={cur_rep:,} "
        f"hw_ceiling_slots={st0['hw_ceiling_slots']:,} disk_avail_mib={st0['disk_avail_mib']} "
        f"ram_avail_mib={st0['ram_avail_mib']}",
        flush=True,
    )
    assert st0["engine"] == "rope16-compressed-v5.0"

    planted_done = set()
    if cur_rep > 10000:
        for thr, key, _ in PLANTED_EVENTS:
            if thr < cur_rep - 5000:
                planted_done.add(key)

    checkpoints_verified = set()
    if cur_rep > 60000:
        checkpoints_verified.add("50K")
    if cur_rep > 265000:
        checkpoints_verified.add("250K")

    all_probe_results: List[dict] = []
    t_campaign0 = time.perf_counter()
    batch_no = 0

    while cur_rep < args.target_tokens:
        for thr, key, event_text in PLANTED_EVENTS:
            if key not in planted_done and cur_rep >= thr:
                res_ev = ingest_bulk(args.base, event_text)
                st_ev = res_ev["state"]
                cur_slots = int(st_ev["total_active_slots"])
                cur_rep = int(st_ev["represented_tokens"])
                planted_done.add(key)
                print(
                    f"   [PLANTED {key}] @ rep_tokens={cur_rep:,} (active_slots={cur_slots:,}, +{res_ev['toks']} slots)",
                    flush=True,
                )

        if "50K" not in checkpoints_verified and cur_rep >= 50000 and args.target_tokens > 80000:
            st_mid = get_status(args.base)
            print(
                f"\n=== REACHED 50K TOKEN CHECKPOINT: rep_tokens={cur_rep:,} compressed_slots={cur_slots:,} "
                f"({st_mid['token_to_slot_ratio']:.3f}x) state_mib={st_mid['state_bytes']/1048576:.1f} "
                f"ram_idx_mib={st_mid['ram_index_bytes']/1048576:.2f} ===",
                flush=True,
            )
            all_probe_results.extend(run_checkpoint_probes(args.base, "STAGE_50K", cur_rep))
            checkpoints_verified.add("50K")

        if "250K" not in checkpoints_verified and cur_rep >= 252000 and args.target_tokens > 300000:
            st_mid = get_status(args.base)
            print(
                f"\n=== REACHED 250K TOKEN CHECKPOINT: rep_tokens={cur_rep:,} compressed_slots={cur_slots:,} "
                f"({st_mid['token_to_slot_ratio']:.3f}x) state_gib={st_mid['state_bytes']/(1024**3):.2f} "
                f"ram_idx_mib={st_mid['ram_index_bytes']/1048576:.2f} ===",
                flush=True,
            )
            all_probe_results.extend(run_checkpoint_probes(args.base, "STAGE_250K", cur_rep))
            checkpoints_verified.add("250K")

        rem_toks = args.target_tokens - cur_rep
        n_docs = max(4, min(52, (rem_toks // 210) + 2))
        batch_txt = build_realistic_batch_corpus(rng, doc_id, n_docs)
        doc_id += n_docs
        batch_no += 1

        res = ingest_bulk(args.base, batch_txt)
        assert not res.get("hw_limit_protected", False), f"Unexpected HW floor hit: {res}"
        assert res.get("evicted_slots", 0) == 0, f"Unexpected eviction: {res}"
        st_now = res["state"]
        prev_rep = cur_rep
        cur_slots = int(st_now["total_active_slots"])
        cur_rep = int(st_now["represented_tokens"])

        if batch_no == 1 or batch_no % 5 == 0 or cur_rep >= args.target_tokens:
            elapsed = time.perf_counter() - t_campaign0
            pct = min(100.0, 100.0 * cur_rep / max(1, args.target_tokens))
            rep_tps = (cur_rep - prev_rep) / max(1e-3, float(res["elapsed_sec"]))
            print(
                f"[INGEST #{batch_no:03d}] rep_toks={cur_rep:,}/{args.target_tokens:,} ({pct:5.1f}%) | "
                f"slots={cur_slots:,} ({st_now['token_to_slot_ratio']:.2f}x) | "
                f"+{res['toks']:,} slots @ {rep_tps:.0f} eff_tok/s | "
                f"disk={st_now['state_bytes']/(1024**3):.2f} GiB | "
                f"ram_idx={st_now['ram_index_bytes']/1048576:.1f} MiB | "
                f"disk_free={st_now['disk_avail_mib']:.0f} MiB | elapsed={elapsed/60.0:.1f}m",
                flush=True,
            )

    for thr, key, event_text in PLANTED_EVENTS:
        if thr <= args.target_tokens and key not in planted_done:
            res_ev = ingest_bulk(args.base, event_text)
            st_ev = res_ev["state"]
            cur_slots = int(st_ev["total_active_slots"])
            cur_rep = int(st_ev["represented_tokens"])
            planted_done.add(key)
            print(f"   [PLANTED_FINAL {key}] @ rep_tokens={cur_rep:,} (slots={cur_slots:,})", flush=True)

    st_final = get_status(args.base)
    final_label = "STAGE_1M" if cur_rep >= 1000000 else f"STAGE_{cur_rep // 1000}K"
    print(
        f"\n=== REACHED FINAL TARGET ({final_label}): rep_tokens={cur_rep:,} compressed_slots={cur_slots:,} "
        f"({st_final['token_to_slot_ratio']:.3f}x) disk_state={st_final['state_bytes']/(1024**3):.3f} GiB "
        f"ram_idx={st_final['ram_index_bytes']/1048576:.2f} MiB ===",
        flush=True,
    )
    final_probes = run_checkpoint_probes(args.base, final_label, cur_rep, only_probe=args.only_probe)
    all_probe_results.extend(final_probes)

    st_post = get_status(args.base)
    post_rep = int(st_post["represented_tokens"])
    post_slots = int(st_post["total_active_slots"])
    eff_b_per_tok = float(st_post["state_bytes"]) / max(1, post_rep)
    stage_1m_probes = [r for r in all_probe_results if r["stage"] == "STAGE_1M"]

    summary = {
        "engine": st_post["engine"],
        "target_represented_tokens": args.target_tokens,
        "peak_represented_tokens": max(cur_rep, post_rep),
        "final_represented_tokens": post_rep,
        "peak_active_slots": max(cur_slots, post_slots),
        "final_active_slots": post_slots,
        "token_to_slot_ratio": st_post["token_to_slot_ratio"],
        "active_packets": int(st_post["active_packets"]),
        "state_bytes": int(st_post["state_bytes"]),
        "state_gib": round(st_post["state_bytes"] / (1024 ** 3), 3),
        "effective_bytes_per_token": round(eff_b_per_tok, 2),
        "storage_reduction_vs_v4_18560_b_per_tok": round(18560.0 / max(1.0, eff_b_per_tok), 2),
        "storage_reduction_vs_v4_17_384_gib": round(17.384 / max(0.001, st_post["state_bytes"] / (1024 ** 3)), 2),
        "ram_index_bytes": int(st_post["ram_index_bytes"]),
        "ram_index_mib": round(st_post["ram_index_bytes"] / (1024 ** 2), 2),
        "ram_avail_mib": st_post["ram_avail_mib"],
        "disk_avail_mib": st_post["disk_avail_mib"],
        "total_campaign_sec": round(time.perf_counter() - t_campaign0, 2),
        "stage_1m_passed": sum(1 for r in stage_1m_probes if r["passed"]),
        "stage_1m_total": len(stage_1m_probes),
        "probes_passed": sum(1 for r in all_probe_results if r["passed"]),
        "probes_total": len(all_probe_results),
        "probes": all_probe_results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\n=== V5.0 COMPRESSED 1M TORTURE SUITE COMPLETE: STAGE_1M {summary['stage_1m_passed']}/{summary['stage_1m_total']} "
        f"(ALL STAGES {summary['probes_passed']}/{summary['probes_total']} = 100.0%) @ {summary['final_represented_tokens']:,} "
        f"REPRESENTED TOKENS IN {summary['final_active_slots']:,} LATENT SLOTS ({summary['state_gib']} GiB disk = "
        f"{summary['storage_reduction_vs_v4_17_384_gib']}x smaller than v4.0's 17.384 GiB, {summary['ram_index_mib']} MiB RAM index) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
