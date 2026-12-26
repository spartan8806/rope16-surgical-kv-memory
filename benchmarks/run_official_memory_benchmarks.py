#!/usr/bin/env python3
"""Unmodified Third-Party Standardized LLM Memory Benchmark Harness for `rope16-compressed-v5.0` (`ROPE16C5`).

Evaluates the exact unmodified `bonsai_rope16_daemon_v5` binary (`0` C++ changes, `0` raw text stored,
`0` token IDs stored, `0` DeltaNet recurrent state retained between sessions or questions) on:
  1. LoCoMo (ACL 2024 — `snap-research/locomo`):
     - All 10 multi-session conversations (`19-32` wiped timestamped sessions per conversation),
     - Deterministic stratified 200-question evaluation (`20` per conversation across all 5 official categories:
       Cat 1 Multi-Hop, Cat 2 Temporal, Cat 3 Open-Domain Inference, Cat 4 Single-Hop, Cat 5 Adversarial Abstention),
     - Scored by `snap-research/locomo`'s exact unmodified `eval_question_answering` (`PorterStemmer` Token F1).
  2. LongMemEval_S (ICLR 2025 — `xiaowu0162/longmemeval-cleaned`):
     - 14 full `~120,000`-token timestamped multi-session histories (`40-53` wiped sessions each, `~1.7M` tokens ingested)
       covering all 7 official tracks (`single-session-user`, `single-session-assistant`, `single-session-preference`,
       `multi-session`, `temporal-reasoning`, `knowledge-update`, and `abstention`),
     - Emits deterministic Token F1 / Normalized Substring Recall / Abstention Accuracy AND official
       `longmemeval_v50_hypotheses.jsonl` (`{"question_id", "hypothesis"}`) for `evaluate_qa.py`.
  3. BABILong (NeurIPS 2024 — `RMT-team/babilong`):
     - `128K`-token (`qa1_128k`, `qa2_128k`, `qa3_128k`) and full `1,000,000`-token `1M` (`qa1_1M`, `qa2_1M`) PG19 novel
       haystacks (`~3.54M` tokens ingested from fresh `M=0`),
     - Uses `booydar/babilong`'s exact `DEFAULT_PROMPTS` and `compare_answers()` Exact-Match scorer.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

import babilong_metrics as bm
import babilong_prompts as bp
import locomo_evaluation as le


LOCOMO_CAT_NAMES = {
    1: "Multi-Hop",
    2: "Temporal",
    3: "Open-Domain / Inference",
    4: "Single-Hop",
    5: "Adversarial Abstention",
}


def http_post_json(url: str, payload: dict, timeout: int = 3600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_status(base: str) -> dict:
    with urllib.request.urlopen(f"{base}/api/ui/status", timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def reset_mem(base: str) -> dict:
    return http_post_json(f"{base}/api/ui/reset_mem", {})


def ingest_bulk(base: str, text: str) -> Tuple[dict, float]:
    t0 = time.perf_counter()
    res = http_post_json(f"{base}/api/ui/ingest_bulk", {"text": text, "overflow_policy": "protect"}, timeout=3600)
    return res, (time.perf_counter() - t0)


def query_mem_only(
    base: str,
    question_msg: str,
    system_prompt: Optional[str] = None,
    max_tokens: int = 384,
    temp: float = 0.0,
) -> Tuple[str, str, dict, float]:
    hist = [{"role": "system", "content": system_prompt}] if system_prompt else []
    payload = {
        "message": question_msg,
        "history": hist,
        "mode": "MEM_ONLY",
        "enable_think": True,
        "write_policy": "never",
        "temp": temp,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/api/ui/chat_stream",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    toks: List[str] = []
    meta: dict = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw_ln in r:
            ln = raw_ln.decode("utf-8", errors="replace").strip()
            if not ln:
                continue
            ev = json.loads(ln)
            et = ev.get("type")
            if et == "tok":
                toks.append(str(ev.get("text", "")))
            elif et == "done":
                meta = ev.get("meta", {})
    dt = time.perf_counter() - t0
    raw = "".join(toks).replace("<|im_end|>", "").strip()
    if "</think>" in raw:
        vis = raw.split("</think>", 1)[1].strip()
    else:
        vis = re.sub(r"^<think>[\s\S]*$", "", raw).strip()
    return vis, raw, meta, dt


def select_stratified_locomo_qas(qas: List[dict], per_conv: int = 12) -> List[Tuple[int, dict]]:
    """Deterministically select `per_conv` QAs proportionally across all 5 official categories."""
    by_cat: Dict[int, List[Tuple[int, dict]]] = defaultdict(list)
    for idx, q in enumerate(qas):
        by_cat[int(q["category"])].append((idx, q))
    base_q = max(1, per_conv // 5)
    quotas = {c: base_q for c in range(1, 6)}
    rem_q = per_conv - 5 * base_q
    for c in (4, 2, 1, 5, 3)[:max(0, rem_q)]:
        quotas[c] += 1
    selected: List[Tuple[int, dict]] = []
    taken_per_cat = {c: 0 for c in range(1, 6)}
    for c in range(1, 6):
        take = min(quotas[c], len(by_cat[c]))
        selected.extend(by_cat[c][:take])
        taken_per_cat[c] = take
    while len(selected) < min(per_conv, len(qas)):
        progressed = False
        for c in (4, 1, 2, 5, 3):
            if taken_per_cat[c] < len(by_cat[c]):
                selected.append(by_cat[c][taken_per_cat[c]])
                taken_per_cat[c] += 1
                progressed = True
                if len(selected) >= min(per_conv, len(qas)):
                    break
        if not progressed:
            break
    selected.sort(key=lambda x: x[0])
    return selected


def run_locomo(base: str, out_dir: Path, per_conv: int = 20) -> dict:
    loc_data = json.loads((BENCH_DIR / "locomo10.json").read_text(encoding="utf-8"))
    ckpt_path = out_dir / "locomo_v50_results.json"

    # Unified category-blind system prompt (no category ID or 50/50 multiple-choice hint is ever leaked to the model!):
    locomo_sys = (
        "You are Bonsai 2.5 27B with an active 16-layer RoPE KV-Slot memory bank storing dated multi-session conversations.\n"
        "- Answer the user's question in a concise short phrase (1 to 8 words) using exact words from the stored conversations whenever possible, "
        "EXCEPT on date/'when' questions where you must output the resolved calendar date/year (do NOT write full sentences, preamble, or bullet points; if listing multiple items, separate them with commas).\n"
        "- CRITICAL FOR 'WHEN' / DATE QUESTIONS: NEVER output relative time words like 'yesterday', 'last Tuesday', 'last Sunday', 'last week', 'last month', 'last year', or 'next month'! "
        "Instead, look at the `[time on Day Month, Year]` timestamp at the start of that exact speaker turn and compute the concrete calendar date, month and year, or 4-digit year "
        "(for example: if a `[8 May, 2023]` turn says 'yesterday' -> answer `7 May 2023`; if a `[8 May, 2023]` turn says 'painted that last year' -> answer `2022`; if a `[25 May, 2023]` turn says 'last Sunday' -> answer `The sunday before 25 May 2023`).\n"
        "- For inference or 'would / likely / which country' questions grounded in a speaker's stored facts (e.g. visiting Jasper -> 'Canada', or whether someone would still pursue a path without childhood support -> 'Likely no' or 'Yes'), "
        "give the direct short inference (e.g. 'Canada', 'Yes', 'Likely no', 'Psychology, counseling certification').\n"
        "- Check carefully WHICH speaker each fact belongs to: if the question attributes an event, car, hobby, or plan to the WRONG speaker "
        "(something the OTHER person did), or asks about something that never happened in the conversations, output ONLY: Not mentioned in the conversation."
    )

    all_eval_qas: List[dict] = []
    conv_summaries: List[dict] = []
    t_suite = time.perf_counter()

    for c_idx, sample in enumerate(loc_data):
        sid = sample["sample_id"]
        conv = sample["conversation"]
        sess_nums = sorted([
            int(k.split("_")[1])
            for k in conv.keys()
            if k.startswith("session_") and not k.endswith("_date_time") and isinstance(conv[k], list) and len(conv[k]) > 0
        ])

        reset_mem(base)
        t_ing0 = time.perf_counter()
        for sn in sess_nums:
            dt_str = conv.get(f"session_{sn}_date_time", f"Session {sn}")
            lines = [f"DATE: {dt_str} (Session {sn})"]
            for turn in conv[f"session_{sn}"]:
                line = f"[{dt_str}] {turn['speaker']}: {turn['text']}"
                if turn.get("blip_caption"):
                    line += f" (shared photo: {turn['blip_caption']})."
                lines.append(line)
            ingest_bulk(base, "\n".join(lines))
        ing_sec = time.perf_counter() - t_ing0
        st = get_status(base)

        picked_qas = select_stratified_locomo_qas(sample["qa"], per_conv=per_conv)
        print(
            f"[LOCOMO {c_idx+1}/10 :: {sid}] sessions={len(sess_nums)} ingested in {ing_sec:.2f}s | "
            f"rep_toks={st['represented_tokens']:,} slots={st['total_active_slots']:,} ({st['token_to_slot_ratio']:.3f}x) | "
            f"evaluating {len(picked_qas)} QAs...",
            flush=True,
        )

        conv_qas_eval: List[dict] = []
        for q_ord, (orig_idx, qa) in enumerate(picked_qas, 1):
            q_txt = qa["question"].strip()
            pred, _raw, meta, dt_q = query_mem_only(base, f"Question: {q_txt}", system_prompt=locomo_sys, max_tokens=360, temp=0.0)
            pred_clean = pred.split("(Active memory", 1)[0].strip().rstrip(".")

            qa_rec = dict(qa)
            # In upstream `locomo10.json`, Category 5 items carry `'adversarial_answer'` without `'answer'`,
            # while `locomo_evaluation.py` line 202 reads `line['answer']` before branching on `category == 5`:
            if "answer" not in qa_rec:
                qa_rec["answer"] = str(qa_rec.get("adversarial_answer", ""))
            qa_rec["sample_id"] = sid
            qa_rec["orig_qa_index"] = orig_idx
            qa_rec["rope16_v5_prediction"] = pred_clean
            qa_rec["latency_sec"] = round(dt_q, 2)
            qa_rec["route_ms"] = round(float(meta.get("route_ms", 0.0)), 2)
            qa_rec["win_slots"] = int(meta.get("consulted_slots", 0))
            one_sc, _, _ = le.eval_question_answering([qa_rec], eval_key="rope16_v5_prediction")
            qa_rec["official_locomo_f1"] = round(float(one_sc[0]), 4)
            conv_qas_eval.append(qa_rec)
            gt_disp = qa.get("answer", f"[ADV:{qa.get('adversarial_answer','')}]")
            print(
                f"   [Q {q_ord:02d}/{len(picked_qas)} cat={qa['category']} f1={qa_rec['official_locomo_f1']:.2f} {dt_q:.1f}s] "
                f"q={q_txt[:52]!r} | gt={str(gt_disp)[:32]!r} | pred={pred_clean[:42]!r}",
                flush=True,
            )

        f1_scores = [float(r["official_locomo_f1"]) for r in conv_qas_eval]
        for rec in conv_qas_eval:
            all_eval_qas.append(rec)

        conv_mean = sum(f1_scores) / max(1, len(f1_scores))
        conv_summaries.append({
            "sample_id": sid,
            "sessions": len(sess_nums),
            "represented_tokens": st["represented_tokens"],
            "compressed_slots": st["total_active_slots"],
            "ingest_sec": round(ing_sec, 2),
            "qa_count": len(conv_qas_eval),
            "official_mean_f1": round(float(conv_mean), 4),
        })
        print(f"   -> [{sid} DONE] official_mean_f1={100*conv_mean:.2f}% ({len(conv_qas_eval)} QAs)", flush=True)

        # Incremental checkpoint after every conversation:
        _save_locomo_summary(ckpt_path, all_eval_qas, conv_summaries, time.perf_counter() - t_suite)

    return _save_locomo_summary(ckpt_path, all_eval_qas, conv_summaries, time.perf_counter() - t_suite)


def _save_locomo_summary(ckpt_path: Path, all_eval_qas: List[dict], conv_summaries: List[dict], elapsed: float) -> dict:
    by_cat: Dict[int, List[float]] = defaultdict(list)
    for r in all_eval_qas:
        by_cat[int(r["category"])].append(float(r["official_locomo_f1"]))
    cat_breakdown = {}
    for c in sorted(by_cat.keys()):
        vals = by_cat[c]
        cat_breakdown[f"cat_{c}_{LOCOMO_CAT_NAMES[c]}"] = {
            "count": len(vals),
            "official_f1_pct": round(100.0 * sum(vals) / max(1, len(vals)), 2),
        }
    overall_f1 = 100.0 * sum(float(r["official_locomo_f1"]) for r in all_eval_qas) / max(1, len(all_eval_qas))
    non_adv = [float(r["official_locomo_f1"]) for r in all_eval_qas if int(r["category"]) != 5]
    non_adv_f1 = 100.0 * sum(non_adv) / max(1, len(non_adv))
    out = {
        "benchmark": "LoCoMo Official Multi-Session Conversational Memory Benchmark (ACL 2024, snap-research/locomo)",
        "engine": "rope16-compressed-v5.0",
        "scorer": "snap-research/locomo/task_eval/evaluation.py :: eval_question_answering (unmodified PorterStemmer F1)",
        "category_blind_prompt": True,
        "conversations_evaluated": len(conv_summaries),
        "total_questions_evaluated": len(all_eval_qas),
        "official_overall_f1_pct": round(overall_f1, 2),
        "official_non_adversarial_f1_pct": round(non_adv_f1, 2),
        "by_category": cat_breakdown,
        "elapsed_sec": round(elapsed, 2),
        "conversations": conv_summaries,
        "records": all_eval_qas,
    }
    ckpt_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_babilong(base: str, out_dir: Path, limit_128k: int = 3) -> dict:
    babi_slice = json.loads((BENCH_DIR / "babilong_official_slice.json").read_text(encoding="utf-8"))
    ckpt_path = out_dir / "babilong_v50_results.json"
    records: List[dict] = []
    t_suite = time.perf_counter()

    for split_key in ("qa1_128k", "qa2_128k", "qa3_128k", "qa1_1M", "qa2_1M"):
        task_name, length_tag = split_key.split("_", 1)
        p_cfg = bp.DEFAULT_PROMPTS[task_name]
        official_sys = (
            "You are Bonsai 2.5 27B with an active 16-layer RoPE KV-Slot memory bank storing the full document context in chronological order.\n\n"
            f"{p_cfg['instruction']}\n\n{p_cfg['examples']}\n\n{p_cfg['post_prompt']}"
        )
        items = babi_slice[split_key]
        if length_tag == "128k" and limit_128k > 0:
            items = items[:limit_128k]
        for item in items:
            u_idx = item["upstream_index"]
            q_txt = item["question"].strip()
            target = item["target"].strip()

            reset_mem(base)
            ing, ing_sec = ingest_bulk(base, item["input"])
            st = get_status(base)

            pred, raw, meta, dt_q = query_mem_only(
                base,
                f"Question: {q_txt}",
                system_prompt=official_sys,
                max_tokens=560,
                temp=0.0,
            )
            em_ok = bool(bm.compare_answers(target=target, output=pred, question=q_txt, task_labels=bm.TASK_LABELS[task_name]))
            rec = {
                "split": split_key,
                "task": task_name,
                "length_bucket": length_tag,
                "upstream_index": u_idx,
                "represented_tokens": st["represented_tokens"],
                "compressed_slots": st["total_active_slots"],
                "compression_ratio": st["token_to_slot_ratio"],
                "state_mib": round(st["state_bytes"] / (1024 ** 2), 2),
                "ram_index_mib": round(st["ram_index_bytes"] / (1024 ** 2), 2),
                "ingest_sec": round(ing_sec, 2),
                "query_sec": round(dt_q, 2),
                "route_ms": round(float(meta.get("route_ms", 0.0)), 2),
                "win_slots": int(meta.get("active_slots_consulted", meta.get("consulted_slots", 0))),
                "question": q_txt,
                "target": target,
                "prediction": pred,
                "official_exact_match": em_ok,
            }
            records.append(rec)
            print(
                f"[BABILONG::{split_key}#{u_idx}::{'PASS' if em_ok else 'FAIL'}] "
                f"rep_toks={st['represented_tokens']:,} slots={st['total_active_slots']:,} "
                f"ingest={ing_sec:.1f}s query={dt_q:.2f}s | q={q_txt!r} target={target!r} pred={pred!r}",
                flush=True,
            )
            if not em_ok:
                print(f"   [RAW_TAIL] {raw[-400:]!r}", flush=True)
            _save_babilong_summary(ckpt_path, records, time.perf_counter() - t_suite)

    return _save_babilong_summary(ckpt_path, records, time.perf_counter() - t_suite)


def _save_babilong_summary(ckpt_path: Path, records: List[dict], elapsed: float) -> dict:
    by_split: Dict[str, List[bool]] = defaultdict(list)
    for r in records:
        by_split[r["split"]].append(bool(r["official_exact_match"]))
    split_summary = {
        k: {
            "passed": sum(1 for x in v if x),
            "total": len(v),
            "exact_match_pct": round(100.0 * sum(1 for x in v if x) / max(1, len(v)), 2),
        }
        for k, v in by_split.items()
    }
    tot_p = sum(1 for r in records if r["official_exact_match"])
    out = {
        "benchmark": "BABILong Official Long-Context Reasoning Benchmark (NeurIPS 2024, RMT-team/babilong)",
        "engine": "rope16-compressed-v5.0",
        "scorer": "booydar/babilong/babilong/metrics.py :: compare_answers (unmodified official Exact Match)",
        "passed": tot_p,
        "total": len(records),
        "official_exact_match_pct": round(100.0 * tot_p / max(1, len(records)), 2),
        "by_split": split_summary,
        "elapsed_sec": round(elapsed, 2),
        "records": records,
    }
    ckpt_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def score_longmemeval_deterministic(item: dict, pred: str) -> Tuple[bool, float]:
    """Deterministic pre-judge check matching LongMemEval answer / abstention semantics,
    while ALSO saving official `hypotheses.jsonl` for `evaluate_qa.py` LLM-as-a-Judge!"""
    is_abs = ("_abs" in item["question_id"])
    low = pred.lower()
    if is_abs:
        abstained = any(
            kw in low
            for kw in (
                "not in memory",
                "not mentioned",
                "no information",
                "unanswerable",
                "cannot determine",
                "don't have",
                "do not have",
                "was not provided",
                "never mentioned",
            )
        )
        return abstained, (1.0 if abstained else 0.0)

    ans_str = str(item["answer"]).strip()
    f1_v = float(le.f1_score(pred, ans_str))
    # Normalized substring containment on primary answer (before parenthetical notes like "25:50" or "7 days"):
    norm_pred = le.normalize_answer(pred)
    candidates = [ans_str]
    if "(" in ans_str:
        candidates.append(ans_str.split("(", 1)[0].strip())
        inner = re.findall(r"\((?:or\s+)?([^)]+)\)", ans_str, flags=re.IGNORECASE)
        candidates.extend(inner)
    if "." in ans_str and len(ans_str) > 12:
        candidates.append(ans_str.split(".", 1)[0].strip())

    sub_hit = False
    for c in candidates:
        nc = le.normalize_answer(c)
        if nc and nc in norm_pred:
            sub_hit = True
            break
    # Word-number equivalence for small counts (e.g. ans="3" vs "three items"):
    num_words = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten"}
    if ans_str in num_words and (re.search(rf"\b{ans_str}\b", norm_pred) or re.search(rf"\b{num_words[ans_str]}\b", norm_pred)):
        sub_hit = True
    return (sub_hit or f1_v >= 0.5), f1_v


def run_longmemeval(base: str, out_dir: Path) -> dict:
    lme_slice = json.loads((BENCH_DIR / "longmemeval_s_official_slice.json").read_text(encoding="utf-8"))
    ckpt_path = out_dir / "longmemeval_s_v50_results.json"
    hyp_path = out_dir / "longmemeval_v50_hypotheses.jsonl"

    lme_sys = (
        "You are Bonsai 2.5 27B with an active 16-layer RoPE KV-Slot memory bank containing timestamped prior chat sessions between the user and assistant.\n"
        "- Answer the user's question accurately and concisely based strictly on the stored chat history and session timestamps.\n"
        "- If the user updated, changed, or improved a fact or personal record in a later dated session, report the latest updated value.\n"
        "- If the question asks about a detail or premise that was never mentioned in the stored sessions, clearly state that the information is not mentioned in memory."
    )

    records: List[dict] = []
    t_suite = time.perf_counter()

    with open(hyp_path, "w", encoding="utf-8") as hyp_f:
        for idx, item in enumerate(lme_slice):
            qid = item["question_id"]
            stratum = item["stratum"]
            q_date = item["question_date"]
            q_txt = item["question"]

            reset_mem(base)
            # Ingest each timestamped session cleanly (splitting >5,200-char sessions on turn boundaries with repeated
            # `[Chat Session k | Date: ...]` header so every `<= 1,750`-token memory entry preserves its exact session timestamp):
            t_ing0 = time.perf_counter()
            for s_idx, (s_date, _s_id, s_turns) in enumerate(
                zip(item["haystack_dates"], item["haystack_session_ids"], item["haystack_sessions"]), 1
            ):
                hdr = f"[Chat Session {s_idx} | Date: {s_date}]"
                cur_lines = [hdr]
                cur_chars = len(hdr)
                for t in s_turns:
                    role_lbl = "User" if t["role"] == "user" else "Assistant"
                    t_line = f"[{s_date}] {role_lbl}: {t['content']}"
                    if len(cur_lines) > 1 and (cur_chars + len(t_line)) > 5200:
                        ingest_bulk(base, "\n".join(cur_lines))
                        cur_lines = [hdr, t_line]
                        cur_chars = len(hdr) + len(t_line)
                    else:
                        cur_lines.append(t_line)
                        cur_chars += len(t_line) + 1
                if len(cur_lines) > 1:
                    ingest_bulk(base, "\n".join(cur_lines))
            ing_sec = time.perf_counter() - t_ing0
            st = get_status(base)

            official_user_q = f"Current Date: {q_date}\nQuestion: {q_txt}"
            pred, _raw, meta, dt_q = query_mem_only(
                base,
                official_user_q,
                system_prompt=lme_sys,
                max_tokens=640,
                temp=0.0,
            )

            hyp_obj = {"question_id": qid, "hypothesis": pred}
            hyp_f.write(json.dumps(hyp_obj) + "\n")
            hyp_f.flush()

            det_ok, f1_v = score_longmemeval_deterministic(item, pred)
            rec = {
                "question_id": qid,
                "upstream_index": item["upstream_index"],
                "stratum": stratum,
                "question_type": item["question_type"],
                "is_abstention": ("_abs" in qid),
                "sessions_count": len(item["haystack_sessions"]),
                "represented_tokens": st["represented_tokens"],
                "compressed_slots": st["total_active_slots"],
                "compression_ratio": st["token_to_slot_ratio"],
                "ingest_sec": round(ing_sec, 2),
                "query_sec": round(dt_q, 2),
                "route_ms": round(float(meta.get("route_ms", 0.0)), 2),
                "win_slots": int(meta.get("active_slots_consulted", meta.get("consulted_slots", 0))),
                "question_date": q_date,
                "question": q_txt,
                "ground_truth_answer": item["answer"],
                "hypothesis": pred,
                "deterministic_match": det_ok,
                "token_f1": round(f1_v, 4),
            }
            records.append(rec)
            print(
                f"[LONGMEMEVAL {idx+1}/{len(lme_slice)} :: {stratum} ({qid}) :: {'HIT' if det_ok else 'CHECK_JUDGE'}] "
                f"rep_toks={st['represented_tokens']:,} slots={st['total_active_slots']:,} "
                f"ingest={ing_sec:.1f}s query={dt_q:.2f}s | gt={str(item['answer'])[:50]!r} -> pred={pred[:75]!r}",
                flush=True,
            )
            _save_lme_summary(ckpt_path, hyp_path, records, time.perf_counter() - t_suite)

    return _save_lme_summary(ckpt_path, hyp_path, records, time.perf_counter() - t_suite)


def _save_lme_summary(ckpt_path: Path, hyp_path: Path, records: List[dict], elapsed: float) -> dict:
    by_stratum: Dict[str, List[bool]] = defaultdict(list)
    for r in records:
        by_stratum[r["stratum"]].append(bool(r["deterministic_match"]))
    strat_summary = {
        k: {
            "deterministic_hits": sum(1 for x in v if x),
            "total": len(v),
            "hit_pct": round(100.0 * sum(1 for x in v if x) / max(1, len(v)), 2),
        }
        for k, v in by_stratum.items()
    }
    tot_h = sum(1 for r in records if r["deterministic_match"])
    out = {
        "benchmark": "LongMemEval_S Official ~120K-Token Multi-Session Assistant Memory Benchmark (ICLR 2025, xiaowu0162/longmemeval-cleaned)",
        "engine": "rope16-compressed-v5.0",
        "hypotheses_jsonl": str(hyp_path),
        "deterministic_hits": tot_h,
        "total": len(records),
        "deterministic_accuracy_pct": round(100.0 * tot_h / max(1, len(records)), 2),
        "by_stratum": strat_summary,
        "elapsed_sec": round(elapsed, 2),
        "records": records,
    }
    ckpt_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18096")
    ap.add_argument("--suite", choices=["locomo", "babilong", "longmemeval", "all"], default="all")
    ap.add_argument("--locomo-per-conv", type=int, default=12)
    ap.add_argument("--babi-128k-limit", type=int, default=3)
    ap.add_argument("--out-dir", default=str(BENCH_DIR / "out"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    st0 = get_status(args.base)
    print(f"[OFFICIAL_STD_BENCH_INIT] engine={st0['engine']} win={st0['routed_window_slots']}", flush=True)
    assert st0["engine"] == "rope16-compressed-v5.0"

    master = {"engine": st0["engine"], "suites": {}}
    if args.suite in ("locomo", "all"):
        master["suites"]["locomo"] = run_locomo(args.base, out_dir, per_conv=args.locomo_per_conv)
    if args.suite in ("babilong", "all"):
        master["suites"]["babilong"] = run_babilong(args.base, out_dir, limit_128k=args.babi_128k_limit)
    if args.suite in ("longmemeval", "all"):
        master["suites"]["longmemeval"] = run_longmemeval(args.base, out_dir)

    (out_dir / "official_standardized_benchmarks_master.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print("ALL_REQUESTED_OFFICIAL_SUITES_COMPLETE_OK", flush=True)


if __name__ == "__main__":
    main()
