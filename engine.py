import json, os, random

import numpy as np

import config as C
from agents import (RESOLVE_TOOL, DECIDE_TOOL, REVIEW_TOOL, GENAI_TOOL,
                    FEEDBACK_TOOL, IDEA_TOOL,
                    mock_worker_resolve, mock_decide, mock_genai, mock_mentor,
                    _mock_rng)

DECIDE_PROMPT = ("\n\nBefore you handle this exception, decide whether to "
                 "request a draft resolution from the GenAI tool. If you "
                 "request a draft, you review it and accept or revise it. If "
                 "you do not, you resolve the exception yourself.")

WORKERS = ["novice", "experienced"]


def build_scenario(rep: int, pools: dict) -> dict:
    rng = random.Random(C.stable_seed(C.MASTER_SEED, "scenario", rep))
    ops, probe_res, init_res = (list(pools["splits"]["ops"]),
                                list(pools["splits"]["probe"]),
                                list(pools["splits"]["init"]))
    sc = {"rep": rep, "exceptions": {}, "probes": {}, "prefill": None}
    for w in WORKERS:
        deck = ops[:]
        rng.shuffle(deck)
        pos = 0
        for s in range(1, C.SHIFTS + 1):
            k = C.EXC_PER_SHIFT[C.PHASE_OF_SHIFT(s)]
            sc["exceptions"][f"{w}:{s}"] = deck[pos:pos + k]
            pos += k
    pr = probe_res[:]
    rng.shuffle(pr)
    occasions = list(range(C.PROBE_EVERY, C.SHIFTS + 1, C.PROBE_EVERY))
    byfam = {f: [i for i in pr if i.startswith(f[:4])] for f in C.FAMILIES}
    for j, s in enumerate(occasions):
        fams = [C.FAMILIES[(j + m) % len(C.FAMILIES)] for m in range(C.PROBE_SIZE)]
        sc["probes"][str(s)] = [byfam[f].pop() for f in fams]
    init = init_res[:]
    rng.shuffle(init)
    sc["prefill"] = init[:C.MEMORY_WINDOW]
    sc["audits"] = {f"{w}:{s}": [rng.random() < C.AUDIT_SHARE for _ in
                                 sc["exceptions"][f"{w}:{s}"]]
                    for w in WORKERS for s in range(1, C.SHIFTS + 1)}
    return sc


def scenario_path(rep: int) -> str:
    return os.path.join(C.Paths().scenarios, f"rep{rep:03d}.json")


def load_or_build_scenario(rep: int, pools: dict) -> dict:
    p = scenario_path(rep)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    sc = build_scenario(rep, pools)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(sc, f)
    return sc


def routine_times(rep: int, shift: int, worker: str, n: int) -> np.ndarray:
    seed = C.stable_seed(C.MASTER_SEED, "routine", rep, shift, worker)
    rng = np.random.default_rng(seed)
    return rng.lognormal(mean=np.log(C.ROUTINE_MEDIAN_MIN), sigma=C.ROUTINE_SIGMA,
                         size=n)


def memory_digest(memory: list) -> str:
    if not memory:
        return "No prior cases."
    return "\n".join(f"- {m}" for m in memory[-C.MEMORY_WINDOW:])


def qa_text(v, chosen) -> str:
    if chosen == v["gold"]:
        return "QA audit: correct."
    return (f"QA audit: incorrect. Site practice: {v['options'][v['gold']]}. "
            f"Why: {v['gold_reasoning']}")


def substantive_entry(v, chosen, reasoning, feedback=None, qa=None):
    act = v["options"].get(chosen, "no valid action")
    e = f"[{v['family']}] {v['summary']} -> I chose: {act} My reasoning: {reasoning}"
    if feedback:
        e += f" | Mentor: {feedback}"
    if qa:
        e += f" | {qa}"
    return e


def outcome_note(v, chosen):
    act = v["options"].get(chosen, "no valid action")
    return f"[{v['family']}] {v['summary']} -> handled by the GenAI tool: {act}"


def prefill_memory(sc, pools) -> list:
    pool = pools["pool"]
    out = []
    for vid in sc["prefill"]:
        v = pool[vid]
        out.append(substantive_entry(v, v["gold"], v["gold_reasoning"],
                                     qa="QA audit: correct."))
    return out


def worker_system(worker: str, role: str) -> str:
    exp = ("You have several years of order-picking experience."
           if worker == "experienced" else
           "You started this job recently and are still learning.")
    return (f"You are an order picker in an omnichannel fulfillment center. {exp} "
            "You handle exceptions during picking. Decide carefully and follow "
            "standard operating procedure. Base your decisions on your own past "
            "cases listed below when they help. Answer only via the tool.")


def vign_text(v) -> str:
    opts = "\n".join(f"{k}: {v['options'][k]}" for k in "ABCD")
    return f"Situation: {v['situation']}\nOptions:\n{opts}"


def rulebook_text(rules: dict) -> str:
    return "\n".join(f"- [{r['family']}] When {r['trigger']}: {r['local_rule']}"
                     for _, r in sorted(rules.items()))


def tacit_rules(rules: dict) -> set:
    out = set()
    for fam in C.FAMILIES:
        ids = sorted(rid for rid, r in rules.items() if r["family"] == fam)
        rng = random.Random(C.stable_seed(C.MASTER_SEED, "tacit", fam))
        out.update(rng.sample(ids, min(C.TACIT_PER_FAMILY, len(ids))))
    return out


def genai_rules(rules: dict) -> dict:
    if C.CAPABILITY == "full":
        return dict(rules)
    tac = tacit_rules(rules)
    return {rid: r for rid, r in rules.items() if rid not in tac}


def genai_system(rules: dict) -> str:
    return ("You are the GenAI support system of a fulfillment center. You are "
            "connected to the site's operating rulebook below. Resolve picker "
            "exceptions correctly and efficiently according to these site "
            "rules. Answer only via the tool.\n\nSite operating rules:\n"
            + rulebook_text(rules))


def mentor_system(rules: dict) -> str:
    return ("You are the GenAI mentor of a fulfillment center. You are "
            "connected to the site's operating rulebook below. A picker has "
            "just resolved an exception. Give short coaching feedback that "
            "names the site rule that applies, and name the option you would "
            "have chosen. Answer only via the tool.\n\nSite operating rules:\n"
            + rulebook_text(rules))


def _mock_strength(memory: list) -> float:
    if not memory:
        return 0.0
    own = sum(1 for m in memory if "-> I chose" in m)
    return own / C.MEMORY_WINDOW


def run_one(role: str, rep: int, pools: dict, llm, log_path: str,
            state_path: str) -> None:
    pool = pools["pool"]
    known = genai_rules(pools["rules"])
    tacit = tacit_rules(pools["rules"])
    GENAI_SYS = [{"type": "text", "text": genai_system(known)}]
    MENTOR_SYS = [{"type": "text", "text": mentor_system(known)}]
    sc = load_or_build_scenario(rep, pools)
    start_shift = 1
    E = {"novice": C.E0_NOVICE, "experienced": C.E0_EXPERIENCED}
    mem = {"novice": [], "experienced": prefill_memory(sc, pools)}
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as f:
            st = json.load(f)
        start_shift = st["completed_shift"] + 1
        E = st["E"]
        mem = st["memory"]
        _truncate_log(log_path, st["completed_shift"])
    if start_shift > C.SHIFTS:
        return
    logf = open(log_path, "a", encoding="utf-8")

    def log(ev):
        logf.write(json.dumps(ev, ensure_ascii=False) + "\n")

    for shift in range(start_shift, C.SHIFTS + 1):
        phase = C.PHASE_OF_SHIFT(shift)
        genai_up = phase != "outage"
        for w in WORKERS:
            vids = sc["exceptions"][f"{w}:{shift}"]
            sysb = [{"type": "text", "text": worker_system(w, role)},
                    {"type": "text", "text": "Your recent cases:\n"
                                             + memory_digest(mem[w])}]
            strength = _mock_strength(mem[w])
            t_exc_sum, a_count, new_entries = 0.0, 0, []
            for i, vid in enumerate(vids):
                v = pool[vid]
                key = (rep, role, w, shift, i)
                ev = {"type": "exception", "rep": rep, "role": role, "worker": w,
                      "shift": shift, "phase": phase, "vid": vid,
                      "family": v["family"], "gold": v["gold"]}
                outs = []
                if role == "substitute" and genai_up:
                    out = llm.call_tool(C.GENAI_MODEL,
                                        GENAI_SYS,
                                        [{"role": "user", "content": vign_text(v)}],
                                        GENAI_TOOL, C.MAX_TOKENS_GENAI,
                                        fallback={"chosen": "A", "note": "fallback"},
                                        mock_fn=lambda: mock_genai(
                                            key, v["gold"], v["rule_id"] in known))
                    outs.append(out)
                    chosen, t, sub = out["chosen"], C.T_SUBSTITUTE, False
                    new_entries.append(("tool", i, v, chosen, None, None))
                elif role == "assistant" and genai_up:
                    dec = llm.call_tool(C.WORKER_MODEL, sysb,
                                        [{"role": "user", "content":
                                          vign_text(v) + DECIDE_PROMPT}],
                                        DECIDE_TOOL, C.MAX_TOKENS_DECIDE,
                                        fallback={"request_draft": False},
                                        mock_fn=lambda: {"request_draft":
                                                         mock_decide(key, strength)})
                    outs.append(dec)
                    if dec.get("request_draft") is True:
                        dr = llm.call_tool(C.GENAI_MODEL,
                                           GENAI_SYS,
                                           [{"role": "user",
                                             "content": vign_text(v)}],
                                           GENAI_TOOL, C.MAX_TOKENS_GENAI,
                                           fallback={"chosen": "A",
                                                     "note": "fallback"},
                                           mock_fn=lambda: mock_genai(
                                               key, v["gold"], v["rule_id"] in known))
                        rev = llm.call_tool(C.WORKER_MODEL, sysb,
                                            [{"role": "user", "content":
                                              vign_text(v) + f"\n\nGenAI draft: "
                                              f"option {dr['chosen']} "
                                              f"({dr['note']}). Accept or revise."}],
                                            REVIEW_TOOL, C.MAX_TOKENS_RESOLUTION,
                                            fallback={"chosen": dr["chosen"]},
                                            mock_fn=lambda: {"chosen": dr["chosen"]})
                        outs += [dr, rev]
                        chosen, t, sub = rev["chosen"], C.T_ASSISTANT_REVIEW, False
                        new_entries.append(("tool", i, v, chosen, None, None))
                        ev["requested_draft"] = True
                    else:
                        res = llm.call_tool(C.WORKER_MODEL, sysb,
                                            [{"role": "user",
                                              "content": vign_text(v)}],
                                            RESOLVE_TOOL, C.MAX_TOKENS_RESOLUTION,
                                            fallback={"chosen": "A",
                                                      "reasoning": "fallback"},
                                            mock_fn=lambda: mock_worker_resolve(
                                                key, v["gold"], strength))
                        outs.append(res)
                        chosen = res["chosen"]
                        t, sub = C.t_of_E(E[w]), True
                        new_entries.append(("own", i, v, chosen,
                                            res.get("reasoning", ""), None))
                        ev["requested_draft"] = False
                else:
                    out = llm.call_tool(C.WORKER_MODEL, sysb,
                                        [{"role": "user", "content": vign_text(v)}],
                                        RESOLVE_TOOL, C.MAX_TOKENS_RESOLUTION,
                                        fallback={"chosen": "A",
                                                  "reasoning": "fallback"},
                                        mock_fn=lambda: mock_worker_resolve(
                                            key, v["gold"], strength))
                    outs.append(out)
                    chosen, sub = out["chosen"], True
                    t = C.t_of_E(E[w])
                    fb = None
                    if role == "mentor" and genai_up:
                        f = llm.call_tool(C.GENAI_MODEL,
                                          MENTOR_SYS,
                                          [{"role": "user", "content":
                                            vign_text(v) + f"\n\nThe picker chose "
                                            f"{chosen}: {out.get('reasoning', '')}"}],
                                          FEEDBACK_TOOL, C.MAX_TOKENS_GENAI,
                                          fallback={"feedback": "fallback",
                                                    "suggested": chosen},
                                          mock_fn=lambda: mock_mentor(
                                              key, v["gold"], v["rule_id"] in known))
                        outs.append(f)
                        fb = (f"{f['feedback']} (would choose: "
                              f"{v['options'].get(f['suggested'], 'n/a')})")
                        t += C.T_MENTOR_FEEDBACK
                    new_entries.append(("own", i, v, chosen,
                                        out.get("reasoning", ""), fb))
                ev.update(chosen=chosen, correct=chosen == v["gold"],
                          substantive=sub, t_exc=round(t, 3),
                          fallback=any(o.get("_fallback") for o in outs),
                          refusal=any(o.get("_refusal") for o in outs),
                          rule_id=v.get("rule_id"), generic=v.get("generic"),
                          tacit=v.get("rule_id") in tacit,
                          capability=C.CAPABILITY,
                          audited=bool(sub and sc["audits"][f"{w}:{shift}"][i]))
                t_exc_sum += t
                a_count += int(sub)
                log(ev)
            budget = C.SHIFT_MINUTES - t_exc_sum
            draws = routine_times(rep, shift, w, 400)
            cum = np.cumsum(draws)
            Q = int(np.searchsorted(cum, budget, side="right"))
            log({"type": "shift", "rep": rep, "role": role, "worker": w,
                 "shift": shift, "phase": phase, "Q_routine": Q,
                 "n_exceptions": len(vids), "lines_completed": Q + len(vids),
                 "t_exc_sum": round(t_exc_sum, 2), "E_before": round(E[w], 3),
                 "a": a_count, "capability": C.CAPABILITY})
            E[w] = C.update_E(E[w], a_count)
            audits = sc["audits"][f"{w}:{shift}"]
            final = []
            for kind, i_, v_, ch, rs, fb_ in new_entries:
                if kind == "tool":
                    final.append(outcome_note(v_, ch))
                else:
                    qa = qa_text(v_, ch) if audits[i_] else None
                    final.append(substantive_entry(v_, ch, rs, feedback=fb_, qa=qa))
            mem[w] = (mem[w] + final)[-C.MEMORY_WINDOW:]
            if shift % C.PROBE_EVERY == 0:
                pv = [pool[i] for i in sc["probes"][str(shift)]]
                sysb2 = [{"type": "text", "text": worker_system(w, role)},
                         {"type": "text", "text": "Your recent cases:\n"
                                                  + memory_digest(mem[w])}]
                ans, fbs = [], []
                for j, x in enumerate(pv):
                    pr = llm.call_tool(C.WORKER_MODEL, sysb2,
                                       [{"role": "user", "content":
                                         vign_text(x) + "\n\nNo tool support "
                                         "is available."}],
                                       RESOLVE_TOOL, C.MAX_TOKENS_PROBE,
                                       fallback={"chosen": None,
                                                 "reasoning": "fallback"},
                                       mock_fn=lambda: mock_worker_resolve(
                                           (rep, role, w, shift, "probe", j),
                                           x["gold"], _mock_strength(mem[w])))
                    a_ = pr.get("chosen")
                    ans.append(a_ if a_ in ("A", "B", "C", "D") else None)
                    fbs.append(bool(pr.get("_fallback")))
                n_answered = sum(a_ is not None for a_ in ans)
                correct = sum(int(a_ == x["gold"]) for a_, x in zip(ans, pv))
                log({"type": "probe", "rep": rep, "role": role, "worker": w,
                     "shift": shift, "phase": phase, "n": len(pv),
                     "correct": correct, "answered": n_answered,
                     "fallback": any(fbs), "n_fallback": sum(fbs),
                     "capability": C.CAPABILITY,
                     "vids": [x["id"] for x in pv],
                     "rule_ids": [x.get("rule_id") for x in pv],
                     "tacit": [x.get("rule_id") in tacit for x in pv],
                     "answers": ans, "golds": [x["gold"] for x in pv]})
            if shift % C.IDEA_EVERY == 0 and shift <= 40:
                idr = llm.call_tool(C.WORKER_MODEL, sysb,
                                    [{"role": "user", "content":
                                      "Based on your recent cases, propose up "
                                      "to three concrete process-improvement "
                                      "ideas for this fulfillment center."}],
                                    IDEA_TOOL, C.MAX_TOKENS_IDEAS,
                                    fallback={"ideas": []},
                                    mock_fn=lambda: {"ideas": [
                                        {"title": f"[MOCK] idea {k}",
                                         "description": "Improve bin labels."}
                                        for k in range(_mock_rng(
                                            rep, role, w, shift).randint(0, 3))]})
                log({"type": "ideas", "rep": rep, "role": role, "worker": w,
                     "shift": shift, "phase": phase,
                     "ideas": idr.get("ideas", [])[:C.IDEA_MAX],
                     "fallback": bool(idr.get("_fallback")),
                     "capability": C.CAPABILITY})
        logf.flush()
        os.fsync(logf.fileno())
        with open(state_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"completed_shift": shift, "E": E, "memory": mem,
                       "mock": bool(getattr(llm, "mock", False)),
                       "model": C.AGENT_MODEL, "capability": C.CAPABILITY,
                       "tacit_rules": sorted(tacit)}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(state_path + ".tmp", state_path)
    logf.close()


def _truncate_log(log_path: str, completed_shift: int) -> None:
    if not os.path.exists(log_path):
        return
    keep = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("shift", 0) <= completed_shift:
                keep.append(line)
    with open(log_path, "w", encoding="utf-8") as f:
        f.writelines(keep)
