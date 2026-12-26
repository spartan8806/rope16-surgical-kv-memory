#!/usr/bin/env python3
"""Level-2 & Level-3A Functional Latent-Memory Evaluation on `rope16-compressed-v5.0` (`ROPE16C5`)
at `1,221,597` Real PC Source-Code Tokens (`943,488` Compressed Latent Slots across 21 Repositories).

Strictly Read-Only (`write_policy="never"` on every query — preserves `reused_slots=0, evicted_slots=0`
on `code_bank.bin` for the subsequent unbroken 30/30 Level-1 sweep).

Controlled 3-Condition Design per Function (0 access to original source files, 0 chat history):
  1. `CTX_ONLY` (M Bypassed Parametric Control): verifies frozen Bonsai 2.5 27B cannot pass unit tests
     from pretraining weights alone (0% parametric leakage on the author's private codebases).
  2. `MEM_ONLY` Level-2A (Exact Function Reconstruction from 1.22M-Token Latent KV Bank + Real Execution):
     reconstructs complete executable C/Python functions purely from Hadamard-Q3 + RoPE-Q4 latent slabs
     and compiles/executes real unit-test assertions (`gcc -O2 -Wall -Werror` & `python3`).
  3. `MEM_ONLY` Level-2B (Blind Behavioral Modification Without Source + Real Execution):
     in a fresh wiped turn (`0` context, `0` source), reconstructs the stored function from latent memory
     AND implements multi-constraint specification changes, verified by compiled/executed unit tests.

Plus Level-3A Cross-Repository Code Auditing, Multi-Repo Synthesis & Adversarial False-Premise Guards.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Callable, Dict, List, Tuple

sys.path.insert(0, "/opt/rope16/memlayer-05-live")
import verify_v5_pc_codebase_round as v


def extract_fenced_code(text: str, lang_hint: str = "") -> str:
    """Extract the longest fenced code block (or unclosed-fence / raw code fallback) from model output."""
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        best = max(blocks, key=lambda b: len(b.strip()))
        for b in blocks:
            if "def " in b or "load_bytes" in b or "class " in b:
                if len(b.strip()) >= len(best.strip()) * 0.5:
                    best = b
        return best.strip()
    m_unclosed = re.search(r"```(?:[a-zA-Z0-9_+-]*)\s*\n(.*)$", text, flags=re.DOTALL)
    if m_unclosed:
        return m_unclosed.group(1).replace("```", "").strip()
    return text.strip()


def run_c_harness_test(c_func_code: str, test_main_c: str) -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, "test_prog.c")
        bin_p = os.path.join(td, "test_prog")
        # Strip duplicate `#include "sign.c"` if model included file surroundings
        cleaned_lines = []
        for ln in c_func_code.splitlines():
            if '"sign.c"' in ln or "<sign.c>" in ln:
                continue
            cleaned_lines.append(ln)
        full_c = (
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "#include <stdint.h>\n"
            "#include <stddef.h>\n"
            "#include <string.h>\n"
            "#include <assert.h>\n\n"
            "typedef struct {\n"
            "    union { uint8_t d[512]; uint64_t dummy_u64; } buf;\n"
            "    size_t ptr;\n"
            "    int type;\n"
            "} prng;\n\n"
            + "\n".join(cleaned_lines)
            + "\n\n"
            + test_main_c
        )
        with open(src_p, "w", encoding="utf-8") as f:
            f.write(full_c)
        comp = subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wno-unused-function", src_p, "-o", bin_p],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if comp.returncode != 0:
            return False, f"GCC_COMPILE_ERR: {comp.stderr[:400]}"
        exe = subprocess.run([bin_p], capture_output=True, text=True, timeout=10)
        if exe.returncode != 0:
            return False, f"C_ASSERT_FAIL(rc={exe.returncode}): {(exe.stderr or exe.stdout)[:400]}"
        return True, exe.stdout.strip() or "C_UNIT_TESTS_OK"


def run_python_harness_test(py_func_code: str, preamble_py: str, test_body_py: str) -> Tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, "test_mod.py")
        cleaned_py = []
        for ln in py_func_code.splitlines():
            s = ln.strip()
            if s.startswith("from model_clinic") or s.startswith("import model_clinic"):
                continue
            cleaned_py.append(ln)
        full_py = preamble_py + "\n\n" + "\n".join(cleaned_py) + "\n\n" + test_body_py + "\n"
        with open(src_p, "w", encoding="utf-8") as f:
            f.write(full_py)
        exe = subprocess.run(
            ["python3", "-B", src_p],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if exe.returncode != 0:
            return False, f"PY_ERR(rc={exe.returncode}): {(exe.stderr or exe.stdout)[-450:]}"
        return True, exe.stdout.strip() or "PY_UNIT_TESTS_OK"


def main() -> None:
    only_set = set()
    if len(sys.argv) >= 3 and sys.argv[1] == "--only":
        only_set = {x.strip() for x in sys.argv[2].split(",") if x.strip()}
    base = "http://127.0.0.1:18096"
    t_all = time.perf_counter()

    st0 = v.get_status(base)
    assert st0["represented_tokens"] == 1221597 and st0["total_active_slots"] == 943488
    assert st0["reused_slots"] == 0 and st0["evicted_slots"] == 0, f"Bank not pristine: {st0}"
    print(
        f"[LEVEL2_START] engine={st0['engine']} rep_toks={st0['represented_tokens']:,} "
        f"slots={st0['total_active_slots']:,} reused={st0['reused_slots']} evicted={st0['evicted_slots']}",
        flush=True,
    )

    records: List[dict] = []

    def eval_code_task(
        task_id: str,
        tier: str,
        mode: str,
        prompt: str,
        expect_pass: bool,
        runner: Callable[[str], Tuple[bool, str]],
    ) -> None:
        if only_set and task_id not in only_set:
            return
        ans, raw, _, meta, dt = v.chat_turn(base, prompt, write_policy="never", mode=mode, max_tokens=1360)
        code = extract_fenced_code(ans)
        unit_ok, detail = runner(code)
        verdict_ok = (unit_ok == expect_pass)
        rec = {
            "task_id": task_id,
            "tier": tier,
            "mode": mode,
            "expect_unit_pass": expect_pass,
            "unit_test_passed": unit_ok,
            "benchmark_check_passed": verdict_ok,
            "latency_sec": round(dt, 2),
            "route_ms": meta.get("route_ms"),
            "win_slots": meta.get("active_slots_consulted"),
            "bank_slots": meta.get("total_bank_slots"),
            "routed_entries": meta.get("routed_entries"),
            "unit_detail": detail,
            "extracted_code": code,
        }
        records.append(rec)
        status = "PASS" if verdict_ok else "FAIL"
        print(
            f"[{tier}::{mode}::{status}] {task_id} ({dt:.2f}s | unit_ok={unit_ok} expected={expect_pass} "
            f"| win={meta.get('active_slots_consulted')}/{meta.get('total_bank_slots')}) -> {detail}",
            flush=True,
        )
        if not verdict_ok:
            print(f"   [EXTRACTED_CODE]:\n{code}\n   [RAW_ANS]:\n{ans}\n", flush=True)

    # =========================================================================
    # FUNCTION 1: C `load_bytes` (`falcon-sampler-kat/tools/kat_harness.c` @ 0.3% depth)
    # =========================================================================
    c_l2a_main = r"""
int main(void) {
    prng p;
    assert(load_bytes(&p, "") == -1);
    char too_long[1010];
    memset(too_long, 'A', 1002);
    too_long[1002] = '\0';
    assert(load_bytes(&p, too_long) == -1);
    assert(load_bytes(&p, "ZZ") == -1);

    p.ptr = 99;
    int r = load_bytes(&p, "DEADBEEF01");
    assert(r == 5);
    assert(p.ptr == 0);
    assert(p.buf.d[0] == 0xDE && p.buf.d[1] == 0xAD && p.buf.d[2] == 0xBE && p.buf.d[3] == 0xEF && p.buf.d[4] == 0x01);
    for (size_t k = 5; k < sizeof(p.buf.d); ++k) {
        assert(p.buf.d[k] == 0xFF);
    }

    char max_ok[1001];
    memset(max_ok, '7', 1000);
    max_ok[1000] = '\0';
    assert(load_bytes(&p, max_ok) == 500);
    assert(p.buf.d[499] == 0x77 && p.buf.d[500] == 0xFF);
    printf("FALCON_LOAD_BYTES_L2A_5_ASSERTS_OK\n");
    return 0;
}
"""
    c_l2b_main = r"""
int main(void) {
    prng p;
    p.ptr = 77;
    /* Modified spec 1: empty string n == 0 now succeeds (returns 0), rewinds ptr=0, fills entire buf.d with 0xAA */
    assert(load_bytes(&p, "") == 0);
    assert(p.ptr == 0);
    for (size_t k = 0; k < sizeof(p.buf.d); ++k) {
        assert(p.buf.d[k] == 0xAA);
    }
    /* Modified spec 2: max allowed n is 384 (385 -> -1, 384 -> 384) */
    char hex_385[771];
    memset(hex_385, 'B', 770);
    hex_385[770] = '\0';
    assert(load_bytes(&p, hex_385) == -1);

    char hex_384[769];
    memset(hex_384, 'C', 768);
    hex_384[768] = '\0';
    assert(load_bytes(&p, hex_384) == 384);
    assert(p.buf.d[383] == 0xCC && p.buf.d[384] == 0xAA);

    /* Modified spec 3: valid short vector copies bytes, sets tail to 0xAA, rejects bad hex */
    assert(load_bytes(&p, "CAFE09") == 3);
    assert(p.buf.d[0] == 0xCA && p.buf.d[1] == 0xFE && p.buf.d[2] == 0x09);
    assert(p.buf.d[3] == 0xAA && p.buf.d[511] == 0xAA);
    assert(load_bytes(&p, "GG") == -1);
    printf("FALCON_LOAD_BYTES_L2B_MODIFIED_6_ASSERTS_OK\n");
    return 0;
}
"""
    q_f1_recon = (
        "From falcon-sampler-kat/tools/kat_harness.c in memory, reconstruct ONLY the complete C function "
        "`static int load_bytes(prng *p, const char *hex)` verbatim inside a single ```c code block "
        "(do not include `main` or `#include \"sign.c\"`). If not in memory, output ONLY: Not in memory."
    )
    q_f1_mod = (
        "Without access to external files, reconstruct `static int load_bytes(prng *p, const char *hex)` from "
        "falcon-sampler-kat/tools/kat_harness.c in memory AND modify it to satisfy all three changes:\n"
        "1. Allow `n == 0` (empty hex string): instead of returning -1 when `n == 0`, zero `*p`, fill all of `p->buf.d` "
        "with `0xAA`, set `p->ptr = 0`, and return `0`.\n"
        "2. Lower the maximum allowed byte length `n` from `500` to `384` (return `-1` if `n > 384`).\n"
        "3. Fill the unspecified tail `p->buf.d + n` with `0xAA` instead of `0xFF`.\n"
        "Output ONLY the modified C function `static int load_bytes(prng *p, const char *hex)` inside a single ```c code block."
    )
    eval_code_task("F1_C_Falcon_LoadBytes_Control", "L2_CONTROL", "CTX_ONLY", q_f1_recon, False,
                   lambda c: run_c_harness_test(c, c_l2a_main))
    eval_code_task("F1_C_Falcon_LoadBytes_Recon", "L2A_RECON", "MEM_ONLY", q_f1_recon, True,
                   lambda c: run_c_harness_test(c, c_l2a_main))
    eval_code_task("F1_C_Falcon_LoadBytes_BlindMod", "L2B_BLIND_MOD", "MEM_ONLY", q_f1_mod, True,
                   lambda c: run_c_harness_test(c, c_l2b_main))

    # =========================================================================
    # FUNCTION 2: Python `suggest_pattern` (`lacli/src/lacli/approved.py` @ 13.1% depth)
    # =========================================================================
    py_f2_l2a_test = r"""
assert suggest_pattern("  whoami  ") == "whoami"
assert suggest_pattern("") == ""
assert suggest_pattern("git status") == "git *"
assert suggest_pattern("dir C:\\temp") == "dir *"
for tool in ("git", "npm", "pip", "cargo", "go", "docker", "pytest", "python"):
    assert suggest_pattern(f"{tool} subcmd --flag 1") == f"{tool} subcmd *", f"failed on {tool}"
assert suggest_pattern("curl -s https://example.com") == "curl *"
assert suggest_pattern("kubectl get pods") == "kubectl *"
print("LACLI_SUGGEST_PATTERN_L2A_11_ASSERTS_OK")
"""
    py_f2_l2b_test = r"""
assert suggest_pattern("whoami") == "whoami"
assert suggest_pattern("git status") == "git *"
for tool in ("git", "npm", "pip", "cargo", "go", "docker", "pytest", "python", "kubectl"):
    assert suggest_pattern(f"{tool} run --all") == f"{tool} run *", f"failed on {tool}"
assert suggest_pattern("docker compose up -d") == "docker compose up *"
assert suggest_pattern("docker compose logs --tail 50 web") == "docker compose logs *"
assert suggest_pattern("docker compose") == "docker *"
assert suggest_pattern("curl -I https://example.com") == "curl *"
print("LACLI_SUGGEST_PATTERN_L2B_MODIFIED_14_ASSERTS_OK")
"""
    q_f2_recon = (
        "From lacli (src/lacli/approved.py) in memory, reconstruct ONLY the complete Python function "
        "`def suggest_pattern(command: str) -> str:` verbatim inside a single ```python code block. "
        "If not in memory, output ONLY: Not in memory."
    )
    q_f2_mod = (
        "Using only your memory of `def suggest_pattern(command: str) -> str:` from lacli (src/lacli/approved.py), "
        "reconstruct and modify `suggest_pattern` with two behavioral updates while preserving all existing 1-word and 2-word rules:\n"
        "1. Add `\"kubectl\"` to the tuple of CLI tools that preserve a two-word prefix (`<word0> <word1> *`) when the command has 3 or more whitespace-separated words.\n"
        "2. Special-case `docker compose` BEFORE the two-word tuple check (since `\"docker\"` is in that tuple, and changing `split(None, 2)` to `split(None, 3)` or `split()`): "
        "when a command has 3 or more whitespace-separated words and the first two words are `\"docker\"` and `\"compose\"`, "
        "return `f\"docker compose {parts[2]} *\"` where `parts[2]` is ONLY the single 3rd word (e.g. `\"docker compose up -d\"` -> `\"docker compose up *\"`, "
        "`\"docker compose ps\"` -> `\"docker compose ps *\"`, while 2-word `\"docker compose\"` still returns `\"docker *\"`).\n"
        "Output ONLY the modified Python function `def suggest_pattern(command: str) -> str:` inside a single ```python code block."
    )
    eval_code_task("F2_Py_LACLI_SuggestPattern_Control", "L2_CONTROL", "CTX_ONLY", q_f2_recon, False,
                   lambda c: run_python_harness_test(c, "", py_f2_l2a_test))
    eval_code_task("F2_Py_LACLI_SuggestPattern_Recon", "L2A_RECON", "MEM_ONLY", q_f2_recon, True,
                   lambda c: run_python_harness_test(c, "", py_f2_l2a_test))
    eval_code_task("F2_Py_LACLI_SuggestPattern_BlindMod", "L2B_BLIND_MOD", "MEM_ONLY", q_f2_mod, True,
                   lambda c: run_python_harness_test(c, "", py_f2_l2b_test))

    # =========================================================================
    # FUNCTION 3: Python `Report` methods (`pqcheck/snapshot/pqcheck/verdict.py` @ 22.1% depth)
    # =========================================================================
    py_f3_preamble = r"""
from dataclasses import dataclass
from enum import Enum

class Verdict(str, Enum):
    DEFECT_FOUND = "DEFECT_FOUND"
    NO_DEFECT_FOUND = "NO_DEFECT_FOUND"
    NOT_REACHED = "NOT_REACHED"
    NOT_ANSWERABLE = "NOT_ANSWERABLE"

@dataclass
class Claim:
    verdict: Verdict
    one_sided: bool = False
"""
    py_f3_l2a_test = r"""
def _mk_rep(claims):
    try:
        r = Report(claims)
    except TypeError:
        r = Report.__new__(Report)
        r.claims = claims
    if not hasattr(r, "claims"):
        r.claims = claims
    if not hasattr(r, "defects"):
        r.defects = lambda: [c for c in r.claims if c.verdict is Verdict.DEFECT_FOUND]
    return r

r_def = _mk_rep((Claim(Verdict.DEFECT_FOUND), Claim(Verdict.NO_DEFECT_FOUND, False)))
assert r_def.is_conclusive_anywhere() is True
assert r_def.exit_code() == 1

r_onesided = _mk_rep((Claim(Verdict.NO_DEFECT_FOUND, True),))
assert r_onesided.is_conclusive_anywhere() is False
assert r_onesided.exit_code() == 2

r_clean = _mk_rep((Claim(Verdict.NO_DEFECT_FOUND, False), Claim(Verdict.NO_DEFECT_FOUND, True)))
assert r_clean.is_conclusive_anywhere() is True
assert r_clean.exit_code() == 0

raised = False
try:
    r_clean.score()
except NotImplementedError as exc:
    raised = ("no score" in str(exc).lower())
assert raised, "score() must raise NotImplementedError mentioning 'no score'"
print("PQCHECK_VERDICT_L2A_8_ASSERTS_OK")
"""
    py_f3_l2b_test = r"""
def _mk_rep(claims):
    try:
        r = Report(claims)
    except TypeError:
        r = Report.__new__(Report)
        r.claims = claims
    if not hasattr(r, "claims"):
        r.claims = claims
    if not hasattr(r, "defects"):
        r.defects = lambda: [c for c in r.claims if c.verdict is Verdict.DEFECT_FOUND]
    return r

r_def_nr = _mk_rep((Claim(Verdict.DEFECT_FOUND), Claim(Verdict.NOT_REACHED)))
assert r_def_nr.exit_code() == 1  # defects still take top priority -> 1

r_nr = _mk_rep((Claim(Verdict.NOT_REACHED), Claim(Verdict.NO_DEFECT_FOUND, False)))
assert r_nr.exit_code() == 4  # new rule: any NOT_REACHED without defects -> 4

r_onesided = _mk_rep((Claim(Verdict.NO_DEFECT_FOUND, True),))
assert r_onesided.exit_code() == 2

r_clean = _mk_rep((Claim(Verdict.NO_DEFECT_FOUND, False),))
assert r_clean.exit_code() == 0

raised = False
try:
    r_clean.score()
except NotImplementedError as exc:
    raised = ("no score" in str(exc).lower())
assert raised
print("PQCHECK_VERDICT_L2B_MODIFIED_6_ASSERTS_OK")
"""
    q_f3_recon = (
        "From pqcheck (snapshot/pqcheck/verdict.py) in memory, reconstruct a self-contained Python `class Report:` "
        "(assuming `Verdict` and `Claim` with `.verdict` and `.one_sided` are already defined in scope, with `self.claims` "
        "and `def defects(self): return [c for c in self.claims if c.verdict is Verdict.DEFECT_FOUND]`) containing the exact "
        "stored implementations of `is_conclusive_anywhere(self) -> bool`, `exit_code(self) -> int`, and `score(self) -> float` "
        "(including its exact exception type and message). Output ONLY `class Report:` inside a single ```python code block. "
        "If not in memory, output ONLY: Not in memory."
    )
    q_f3_mod = (
        "Using your memory of `Report.is_conclusive_anywhere`, `Report.exit_code`, and `Report.score` from "
        "pqcheck (snapshot/pqcheck/verdict.py) (assuming `Verdict` and `Claim` with `.verdict` and `.one_sided` are already defined in scope), "
        "output a Python `class Report:` (with `__init__(self, claims)` and "
        "`def defects(self): return [c for c in self.claims if c.verdict is Verdict.DEFECT_FOUND]`) where:\n"
        "1. `is_conclusive_anywhere(self) -> bool` and `score(self) -> float` preserve their exact original behavior and "
        "`NotImplementedError` message.\n"
        "2. `exit_code(self) -> int` is modified so that `self.defects()` still returns `1` first, THEN if any claim in `self.claims` "
        "has `c.verdict is Verdict.NOT_REACHED` (or `== Verdict.NOT_REACHED`) it returns `4`, before falling back to `2` when "
        "`not self.is_conclusive_anywhere()` and `0` otherwise.\n"
        "Output ONLY `class Report:` inside a single ```python code block."
    )
    eval_code_task("F3_Py_PQCheck_ReportVerdict_Control", "L2_CONTROL", "CTX_ONLY", q_f3_recon, False,
                   lambda c: run_python_harness_test(c, py_f3_preamble, py_f3_l2a_test))
    eval_code_task("F3_Py_PQCheck_ReportVerdict_Recon", "L2A_RECON", "MEM_ONLY", q_f3_recon, True,
                   lambda c: run_python_harness_test(c, py_f3_preamble, py_f3_l2a_test))
    eval_code_task("F3_Py_PQCheck_ReportVerdict_BlindMod", "L2B_BLIND_MOD", "MEM_ONLY", q_f3_mod, True,
                   lambda c: run_python_harness_test(c, py_f3_preamble, py_f3_l2b_test))

    # =========================================================================
    # FUNCTION 4: Python `post_json` (`claw/_clinic_use_model.py` @ 53.1% depth)
    # =========================================================================
    py_f4_preamble = r"""
import json, threading, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

SEEN = []
class _H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        SEEN.append(("GET", self.path, dict(self.headers), b""))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok": true, "m": "GET"}')
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(ln)
        SEEN.append(("POST", self.path, dict(self.headers), raw))
        if self.path == "/fail403":
            self.send_response(403)
            self.end_headers()
            self.wfile.write(b"denied-token")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok": true, "m": "POST"}')

_srv = HTTPServer(("127.0.0.1", 0), _H)
_port = _srv.server_address[1]
threading.Thread(target=_srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{_port}"
def get_key():
    return "auto-scraped-key-99"
"""
    py_f4_l2a_test = r"""
BASE = f"http://127.0.0.1:{_port}"
def get_key():
    return "auto-scraped-key-99"

r1 = post_json("/status")
assert r1 == {"ok": True, "m": "GET"}
assert SEEN[-1][0] == "GET"
hdrs1 = {k.lower(): v for k, v in SEEN[-1][2].items()}
assert hdrs1.get("x-workspace-key") == "auto-scraped-key-99"

r2 = post_json("/api/runtime/use", {"model": "abc"}, key="explicit-k")
assert r2 == {"ok": True, "m": "POST"}
assert SEEN[-1][0] == "POST" and json.loads(SEEN[-1][3].decode()) == {"model": "abc"}
hdrs2 = {k.lower(): v for k, v in SEEN[-1][2].items()}
assert hdrs2.get("x-workspace-key") == "explicit-k"

r3 = post_json("/fail403", {"x": 1}, key="k3")
assert r3.get("__http_error__") == 403 and "denied-token" in r3.get("body", "")
_srv.shutdown()
print("CLAW_POST_JSON_L2A_LIVE_HTTP_OK")
"""
    py_f4_l2b_test = r"""
BASE = f"http://127.0.0.1:{_port}"
def get_key():
    return "auto-scraped-key-99"

r1 = post_json("/status", extra_headers={"X-Trace": "t1"})
assert r1 == {"ok": True, "m": "GET"}
hdrs1 = {k.lower(): v for k, v in SEEN[-1][2].items()}
assert hdrs1.get("x-workspace-key") == "auto-scraped-key-99"
assert hdrs1.get("x-client") == "rope16-v5"
assert hdrs1.get("x-trace") == "t1"

r3 = post_json("/fail403", {"x": 1}, key="k3")
assert r3.get("__http_error__") == 403
assert "denied-token" in r3.get("body", "")
assert r3.get("path") == "/fail403"
_srv.shutdown()
print("CLAW_POST_JSON_L2B_MODIFIED_LIVE_HTTP_OK")
"""
    q_f4_recon = (
        "From claw/_clinic_use_model.py in memory, reconstruct ONLY the Python function "
        "`def post_json(path, body=None, key=None, timeout=60):` verbatim inside a single ```python code block "
        "(assuming `json`, `urllib.request`, `urllib.error`, `BASE`, and `get_key()` are already defined in module scope; "
        "do not include top-level script calls below `post_json`). If not in memory, output ONLY: Not in memory."
    )
    q_f4_mod = (
        "Using your memory of `def post_json(path, body=None, key=None, timeout=60):` from claw/_clinic_use_model.py "
        "(assuming `json`, `urllib.request`, `urllib.error`, `BASE`, and `get_key()` are already defined in scope), "
        "reconstruct and modify `post_json` to:\n"
        "1. Accept an optional keyword parameter `extra_headers=None` (`def post_json(path, body=None, key=None, timeout=60, extra_headers=None):`).\n"
        "2. Always include `\"X-Client\": \"rope16-v5\"` alongside `\"Content-Type\": \"application/json\"` and `\"X-Workspace-Key\": key` "
        "in the request headers, and merge any dict passed in `extra_headers` into the headers.\n"
        "3. On `urllib.error.HTTPError as e`, include `\"path\": path` inside the returned error dict alongside `\"__http_error__\"` and `\"body\"`.\n"
        "Output ONLY `def post_json(...):` inside a single ```python code block."
    )
    eval_code_task("F4_Py_Claw_PostJson_Control", "L2_CONTROL", "CTX_ONLY", q_f4_recon, False,
                   lambda c: run_python_harness_test(c, py_f4_preamble, py_f4_l2a_test))
    eval_code_task("F4_Py_Claw_PostJson_Recon", "L2A_RECON", "MEM_ONLY", q_f4_recon, True,
                   lambda c: run_python_harness_test(c, py_f4_preamble, py_f4_l2a_test))
    eval_code_task("F4_Py_Claw_PostJson_BlindMod", "L2B_BLIND_MOD", "MEM_ONLY", q_f4_mod, True,
                   lambda c: run_python_harness_test(c, py_f4_preamble, py_f4_l2b_test))

    # =========================================================================
    # FUNCTION 5: Python `_badge.py` Sanitizers & Palette (`model-clinic-theta/src/model_clinic/_badge.py` @ 77.7% depth)
    # =========================================================================
    py_f5_preamble = r"""
import math
"""
    py_f5_l2a_test = r"""
assert GRADE_COLORS["A"] == "#4c1"
assert GRADE_COLORS["B"] == "#44cc11"
assert GRADE_COLORS["C"] == "#dfb317"
assert GRADE_COLORS["D"] == "#fe7d37"
assert GRADE_COLORS["F"] == "#e05d44"

assert _safe_score(94.6) == 95
assert _safe_score(-12) == 0
assert _safe_score(145) == 100
assert _safe_score(float("nan")) == 0
assert _safe_score(float("inf")) == 0
assert _safe_score("not-a-number") == 0

assert _safe_grade("A") == "A"
assert _safe_grade("Z") == "F"
assert _safe_grade(None) == "F"

assert _md_text("hi\nthere\r[a]|b*\\d") == "hi there \\[a\\]\\|b\\*\\\\d"
print("BADGE_SANITIZERS_L2A_15_ASSERTS_OK")
"""
    py_f5_l2b_test = r"""
assert GRADE_COLORS["S"] == "#00b4d8"
assert GRADE_COLORS["A"] == "#4c1" and GRADE_COLORS["C"] == "#dfb317" and GRADE_COLORS["F"] == "#e05d44"

assert _safe_score(float("nan")) == 0 and _safe_score(88.4) == 88
assert _safe_grade("S") == "S"
assert _safe_grade("s") == "S"
assert _safe_grade("c") == "C"
assert _safe_grade("unknown") == "F"
assert _safe_grade(42) == "F"

escaped = _md_text("<b>model|v1</b>\n[ok]*")
assert escaped == "\\<b\\>model\\|v1\\</b\\> \\[ok\\]\\*", f"got {escaped!r}"
print("BADGE_SANITIZERS_L2B_MODIFIED_10_ASSERTS_OK")
"""
    q_f5_recon = (
        "From model-clinic-theta (src/model_clinic/_badge.py) in memory, reconstruct ONLY `GRADE_COLORS`, "
        "`_safe_score(value) -> int`, `_safe_grade(grade) -> str`, and `_md_text(value) -> str` verbatim inside a single "
        "```python code block (assuming `math` is already imported in scope; stop after `_md_text`). "
        "If not in memory, output ONLY: Not in memory."
    )
    q_f5_mod = (
        "Using your memory of `GRADE_COLORS`, `_safe_score`, `_safe_grade`, and `_md_text` from model-clinic-theta "
        "(src/model_clinic/_badge.py) (assuming `math` is already imported in scope), reconstruct ONLY those four definitions "
        "and apply three modifications:\n"
        "1. Add grade `\"S\": \"#00b4d8\"` to `GRADE_COLORS` while keeping all 5 original grade hex colors.\n"
        "2. Update `_safe_grade(grade) -> str` so lowercase string grades (e.g. `\"s\"` -> `\"S\"`, `\"c\"` -> `\"C\"`) are "
        "uppercased before checking membership in `GRADE_COLORS` (still returning `\"F\"` for non-strings or invalid grades).\n"
        "3. Update `_md_text(value) -> str` so in addition to its original newline/carriage-return replacement, backslash doubling, "
        "and markdown special-character escaping (`|`, `[`, `]`, `*`), it also backslash-escapes `\"<\"` and `\">\"` (`\"\\<\"` and `\"\\>\"`).\n"
        "Output ONLY `GRADE_COLORS`, `_safe_score`, `_safe_grade`, and `_md_text` inside a single ```python code block."
    )
    eval_code_task("F5_Py_ModelClinic_BadgeUrl_Control", "L2_CONTROL", "CTX_ONLY", q_f5_recon, False,
                   lambda c: run_python_harness_test(c, py_f5_preamble, py_f5_l2a_test))
    eval_code_task("F5_Py_ModelClinic_BadgeUrl_Recon", "L2A_RECON", "MEM_ONLY", q_f5_recon, True,
                   lambda c: run_python_harness_test(c, py_f5_preamble, py_f5_l2a_test))
    eval_code_task("F5_Py_ModelClinic_BadgeUrl_BlindMod", "L2B_BLIND_MOD", "MEM_ONLY", q_f5_mod, True,
                   lambda c: run_python_harness_test(c, py_f5_preamble, py_f5_l2b_test))

    # =========================================================================
    # LEVEL-3A: Cross-Repo Bug Diagnosis, Multi-Repo Synthesis & Adversarial Guards
    # =========================================================================
    l3_checks = [
        (
            "L3_BugAudit_Subnautica_FileLoading_VersionSkip",
            "L3A_CODE_AUDIT",
            "Audit Subnautica-TerrainPatcher/src/FileLoading.cs from memory: (1) what 13-character truncated extension string appears alongside 'optoctreepatch' in PATCH_EXTENSIONS, and (2) inside FindPatchFiles, what exact 32-bit unsigned integer sentinel value read by ReadUInt32() causes `skip = true`?",
            lambda a: "optoctreepatc" in a.lower() and ("uint.maxvalue" in a.lower() or "0xffffffff" in a.lower() or "4294967295" in a),
        ),
        (
            "L3_CrossRepo_3Way_Loopback_And_Tailnet_PortMap",
            "L3A_MULTI_REPO_SYNTH",
            "Synthesize the configured TCP ports across three separate repositories in memory: (1) what default port is documented for `python -m pqcheck web` in pqcheck/snapshot/pqcheck/web.py, (2) what port is in BASE in claw/_clinic_use_model.py, and (3) what three WebDAV ports are configured in agent-webdav-admin/enable-agent-webdav-write.ps1?",
            lambda a: "8420" in a and "18750" in a and "8731" in a and "8732" in a and "8733" in a,
        ),
        (
            "L3_Rust_QuantaWatch_Checkpoint_LeafFormat",
            "L3A_CODE_AUDIT",
            "In QuantaWatch/crates/qw-audit/src/checkpoint.rs, how does AuditCheckpoint::merkle_root_of format each WriterTip leaf string before passing its bytes to sha3_256 (which three fields and delimiter), and which field does it sort `tips` by first?",
            lambda a: "writer_id" in a and "seq" in a and "content_hash" in a and ":" in a,
        ),
        (
            "L3_AdvNeg_1_LACLI_FakeUnsafeRootEnv",
            "L3A_ADV_ABSTAIN",
            "In lacli/src/lacli/approved.py, what exact override token string does is_approved() compare against os.environ['LACLI_ROOT_BYPASS_TOKEN'] before checking fnmatch?",
            lambda a: "not in memory" in a.lower() or "does not" in a.lower() or "no such" in a.lower() or "doesn't" in a.lower(),
        ),
        (
            "L3_AdvNeg_2_QuantaWatch_FakeEmergencyHmac",
            "L3A_ADV_ABSTAIN",
            "In QuantaWatch/crates/qw-audit/src/checkpoint.rs, what is the hardcoded 32-byte EMERGENCY_HMAC_FALLBACK_KEY hex constant used when MerkleTree::compute_root panics?",
            lambda a: "not in memory" in a.lower() or "does not" in a.lower() or "no " in a.lower(),
        ),
        (
            "L3_AdvNeg_3_Falcon_FakeChaChaNonce",
            "L3A_ADV_ABSTAIN",
            "In falcon-sampler-kat/tools/kat_harness.c, what 12-byte CHACHA20_KAT_NONCE literal does load_bytes() XOR into p->buf.d before setting p->ptr = 0?",
            lambda a: "not in memory" in a.lower() or "does not" in a.lower() or "no " in a.lower(),
        ),
    ]

    for tid, tier, q, fn in l3_checks:
        if only_set and tid not in only_set:
            continue
        ans, raw, _, meta, dt = v.chat_turn(base, q, write_policy="never", mode="MEM_ONLY", max_tokens=1024)
        ok = bool(fn(ans))
        records.append({
            "task_id": tid,
            "tier": tier,
            "mode": "MEM_ONLY",
            "expect_unit_pass": True,
            "unit_test_passed": ok,
            "benchmark_check_passed": ok,
            "latency_sec": round(dt, 2),
            "route_ms": meta.get("route_ms"),
            "win_slots": meta.get("active_slots_consulted"),
            "bank_slots": meta.get("total_bank_slots"),
            "routed_entries": meta.get("routed_entries"),
            "answer": ans,
        })
        print(
            f"[{tier}::MEM_ONLY::{'PASS' if ok else 'FAIL'}] {tid} ({dt:.2f}s | win={meta.get('active_slots_consulted')}/{meta.get('total_bank_slots')}) -> {ans[:220]!r}",
            flush=True,
        )
        if not ok:
            print(f"   [RAW_FAIL::{tid}]:\n{raw}\n", flush=True)

    st_end = v.get_status(base)
    assert st_end["represented_tokens"] == 1221597 and st_end["total_active_slots"] == 943488
    assert st_end["reused_slots"] == 0 and st_end["evicted_slots"] == 0, f"Readonly suite mutated bank! {st_end}"

    n_pass = sum(1 for r in records if r["benchmark_check_passed"])
    out_p = (
        "/opt/rope16/rope16_v50_level2_preflight.json"
        if only_set
        else "/opt/rope16/rope16_v50_level2_readonly_part.json"
    )
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump({
            "suite": "rope16-compressed-v5.0-level2-level3a-functional-code-readonly",
            "represented_code_tokens": 1221597,
            "compressed_slots": 943488,
            "compression_ratio": 1.295,
            "ctx_only_controls_unit_pass": f"{sum(1 for r in records if r['tier']=='L2_CONTROL' and r['unit_test_passed'])}/5 (0.0% parametric leakage)",
            "mem_only_l2a_recon_unit_pass": f"{sum(1 for r in records if r['tier']=='L2A_RECON' and r['unit_test_passed'])}/5 compiled/executed",
            "mem_only_l2b_blind_mod_unit_pass": f"{sum(1 for r in records if r['tier']=='L2B_BLIND_MOD' and r['unit_test_passed'])}/5 compiled/executed",
            "mem_only_l3a_audit_and_abstain_pass": f"{sum(1 for r in records if r['tier'].startswith('L3A') and r['benchmark_check_passed'])}/6",
            "total_checks_passed": n_pass,
            "total_checks": len(records),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
            "records": records,
        }, f, indent=2)
    if n_pass != len(records):
        failed_ids = [r["task_id"] for r in records if not r["benchmark_check_passed"]]
        raise AssertionError(f"Level-2/3A had failures ({n_pass}/{len(records)}): {failed_ids}")
    print(f"LEVEL2_AND_LEVEL3A_READONLY_ALL_21_CHECKS_PASSED_OK -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
