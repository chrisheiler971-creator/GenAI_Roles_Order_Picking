import glob, json, os, sys

import numpy as np

import config as C
import engine, vignettes


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    return bool(cond)


def main():
    ok = True
    closure = 1 - (1 + 150) ** (-C.BETA)
    ok &= check("calibration t(E=150)", closure > 0.80, f"closure={closure:.3f}")
    ok &= check("steady state", abs(3 / (1 - C.LAMBDA) - C.E0_EXPERIENCED) < 1e-9)

    pools = {"pool": vignettes.mock_pool(), "rules": vignettes.mock_rules()}
    pools["splits"] = vignettes.splits(pools["pool"])
    s1 = engine.build_scenario(3, pools)
    s2 = engine.build_scenario(3, pools)
    ok &= check("scenario determinism", json.dumps(s1) == json.dumps(s2))
    r1 = engine.routine_times(3, 7, "novice", 50)
    r2 = engine.routine_times(3, 7, "novice", 50)
    ok &= check("routine-time determinism", np.allclose(r1, r2))
    import subprocess
    probe = ("import json, engine; print(json.dumps([list(map(float, "
             "engine.routine_times(3, 7, 'novice', 5))), "
             "engine.build_scenario(2, __import__('json').loads(open('_pools_tmp.json').read()))"
             "['exceptions']['novice:1']]))")
    with open("_pools_tmp.json", "w") as f:
        json.dump(pools, f)
    outs = {subprocess.run([sys.executable, "-c", probe], capture_output=True,
                           text=True).stdout for _ in range(2)}
    os.remove("_pools_tmp.json")
    ok &= check("seeds identical across separate processes (CRN on resume)",
                len(outs) == 1 and outs != {""})
    med = np.median(engine.routine_times(1, 1, "novice", 20000))
    ok &= check("routine median ~2.0", abs(med - 2.0) < 0.05, f"median={med:.3f}")

    evs = []
    for p in glob.glob(os.path.join(C.Paths().runs, "*.events.jsonl")):
        with open(p, encoding="utf-8") as f:
            evs += [json.loads(l) for l in f]
    if not evs:
        print("(no run logs yet; run `python3 runner.py --mock --reps 2` first)")
        sys.exit(0 if ok else 1)
    ex = [e for e in evs if e["type"] == "exception"]
    sh = [e for e in evs if e["type"] == "shift"]

    def share(role, phase):
        s = [e["substantive"] for e in ex if e["role"] == role
             and e["phase"] == phase]
        return sum(s) / len(s)
    ok &= check("L baseline normal == 1", share("baseline", "normal") == 1.0)
    ok &= check("L mentor normal == 1", share("mentor", "normal") == 1.0)
    ok &= check("L substitute normal == 0", share("substitute", "normal") == 0.0)
    ok &= check("L substitute outage == 1", share("substitute", "outage") == 1.0)
    av = [e["substantive"] for e in ex if e["role"] == "assistant"
          and e["phase"] != "outage"]
    ok &= check("L assistant varies", 0.0 < sum(av) / len(av) < 1.0,
                f"mean={sum(av)/len(av):.2f}")

    ok &= check("time budget respected",
                all(s["t_exc_sum"] <= C.SHIFT_MINUTES for s in sh))
    ok &= check("Q positive", all(s["Q_routine"] > 0 for s in sh))

    key = {}
    crn = True
    for e in ex:
        k = (e["rep"], e["worker"], e["shift"])
        key.setdefault(k, {}).setdefault(e["role"], []).append(e["vid"])
    for k, byrole in key.items():
        vals = ["|".join(v) for v in byrole.values()]
        crn &= len(set(vals)) == 1
    ok &= check("CRN: identical exception streams across roles", crn)

    eb = [s for s in sh if s["role"] == "baseline"
          and s["worker"] == "experienced" and s["phase"] == "normal"]
    drift = max(abs(s["E_before"] - C.E0_EXPERIENCED) for s in eb)
    ok &= check("experienced baseline E stays at 150 (normal phase)",
                drift < 1e-6, f"max drift={drift:.2e}")

    sn = [s for s in sh if s["role"] == "substitute"
          and s["worker"] == "novice" and s["phase"] != "outage"]
    ok &= check("substitute novice E == 0 pre-outage",
                max(s["E_before"] for s in sn) == 0.0)

    pools2 = {"pool": vignettes.mock_pool(), "rules": vignettes.mock_rules()}
    ok &= check("every vignette has a known rule and generic != gold",
                all(v["rule_id"] in pools2["rules"] and v["generic"] != v["gold"]
                    for v in pools2["pool"].values()))
    sc = engine.build_scenario(0, {**pools2, "splits": vignettes.splits(pools2["pool"])})
    share = sum(sum(a) for a in sc["audits"].values()) / sum(len(a) for a in sc["audits"].values())
    ok &= check("audit share ~ AUDIT_SHARE", abs(share - C.AUDIT_SHARE) < 0.05,
                f"share={share:.2f}")
    aud = [e for e in ex if e["phase"] == "normal"]
    by_slot = {}
    for e in aud:
        by_slot.setdefault((e["rep"], e["worker"], e["shift"], e["vid"]), set()).add(
            (e["role"], e["audited"]))
    same = all(len({a for r, a in s if r in ("baseline", "mentor")}) <= 1
               for s in by_slot.values())
    ok &= check("CRN: QA audit draws identical across roles", same)
    states = {}
    for p in glob.glob(os.path.join(C.Paths().runs, "*.state.json")):
        with open(p, encoding="utf-8") as f:
            states[os.path.basename(p)] = json.load(f)["memory"]
    import re as _re
    letter = _re.compile(r"-> I chose [A-D]:")
    if states:
        ok &= check("memory stores action text, never a bare letter",
                    not any(letter.search(m) for mm in states.values()
                            for w in mm.values() for m in w))
        base = [m for k, mm in states.items() if k.startswith("baseline")
                for m in mm["novice"]]
        ok &= check("baseline memory receives QA feedback",
                    any("QA audit:" in m for m in base))
    else:
        print("[SKIP] memory checks: no checkpoint files (*.state.json) in the run folder")
    sub_mid = []
    for p in glob.glob(os.path.join(C.Paths().runs, "substitute_*.events.jsonl")):
        with open(p, encoding="utf-8") as f:
            sub_mid += [json.loads(l) for l in f]
    ok &= check("substitute: no audits while GenAI is available",
                not any(e.get("audited") for e in sub_mid
                        if e["type"] == "exception" and e["phase"] != "outage"))
    ok &= check("GenAI system prompt contains the rulebook",
                "Site operating rules" in engine.genai_system(pools2["rules"])
                and all(r["local_rule"] in engine.genai_system(pools2["rules"])
                        for r in pools2["rules"].values()))

    tac = engine.tacit_rules(pools2["rules"])
    ok &= check("one tacit rule per family (6 of 24)",
                len(tac) == len(C.FAMILIES) * C.TACIT_PER_FAMILY and
                {pools2["rules"][r]["family"] for r in tac} == set(C.FAMILIES))
    ok &= check("tacit choice is fixed (seeded)", tac == engine.tacit_rules(pools2["rules"]))
    cap0 = C.CAPABILITY
    C.CAPABILITY = "documented"
    doc = engine.genai_rules(pools2["rules"])
    sys_doc = engine.genai_system(doc)
    C.CAPABILITY = "full"
    full = engine.genai_rules(pools2["rules"])
    C.CAPABILITY = cap0
    ok &= check("documented: GenAI sees 18 rules, never a tacit one",
                len(doc) == 18 and not (set(doc) & tac)
                and not any(pools2["rules"][r]["local_rule"] in sys_doc for r in tac))
    ok &= check("full: GenAI sees all 24 rules", len(full) == 24)
    ok &= check("events carry the capability condition",
                all(e.get("capability") == C.CAPABILITY for e in evs
                    if e["type"] in ("exception", "probe", "shift", "ideas")))
    prb = [e for e in evs if e["type"] == "probe"]
    ok &= check("probes logged per item (5 answers, golds, rules)",
                all(len(e["answers"]) == len(e["golds"]) == len(e["rule_ids"]) == e["n"]
                    and e["correct"] == sum(a == g for a, g in zip(e["answers"], e["golds"]))
                    for e in prb))
    ad = [e for e in ex if e["role"] == "assistant" and e["phase"] != "outage"]
    ok &= check("assistant: both reliance choices occur (mock)",
                {e["requested_draft"] for e in ad} == {True, False})
    sub_doc = [e for e in ex if e["role"] == "substitute" and e["phase"] != "outage"]
    if C.CAPABILITY == "documented" and sub_doc:
        acc_t = [e["correct"] for e in sub_doc if e["tacit"]]
        acc_d = [e["correct"] for e in sub_doc if not e["tacit"]]
        ok &= check("documented: GenAI errs on tacit rules (mock)",
                    sum(acc_t) / len(acc_t) < sum(acc_d) / len(acc_d),
                    f"tacit={sum(acc_t)/len(acc_t):.2f} documented={sum(acc_d)/len(acc_d):.2f}")
    full_dir = "data/runs_full"
    if os.path.isdir(full_dir):
        fe = []
        for p_ in glob.glob(os.path.join(full_dir, "*.events.jsonl")):
            with open(p_, encoding="utf-8") as f:
                fe += [json.loads(l) for l in f]
        ok &= check("full-capability runs are separate and labelled",
                    fe and all(e.get("capability") == "full" for e in fe
                               if e["type"] in ("exception", "probe", "shift", "ideas")))
        k1 = {(e["rep"], e["worker"], e["shift"], e["vid"]) for e in ex if e["role"] == "baseline"}
        k2 = {(e["rep"], e["worker"], e["shift"], e["vid"]) for e in fe
              if e["type"] == "exception" and e["role"] == "baseline"}
        shared = {k[0] for k in k1} & {k[0] for k in k2}
        ok &= check("CRN: identical exception streams across capability conditions",
                    bool(shared) and {k for k in k1 if k[0] in shared}
                    == {k for k in k2 if k[0] in shared},
                    f"shared reps: {len(shared)}")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
