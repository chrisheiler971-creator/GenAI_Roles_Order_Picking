import json, os, random, sys
from collections import Counter, defaultdict

import config as C
import agents
import engine
import vignettes


def pick_items(pool, ops_ids, per_family=15):
    rng = random.Random(C.MASTER_SEED + 99)
    out = []
    for fam in C.FAMILIES:
        cand = sorted(i for i in ops_ids if pool[i]["family"] == fam)
        rng.shuffle(cand)
        out += cand[:per_family]
    return out


def main():
    p = C.Paths().pools
    if not os.path.exists(p):
        sys.exit("data/pools.json not found; run python3 vignettes.py first.")
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("version") != vignettes.POOL_VERSION or "rules" not in data:
        sys.exit("data/pools.json has the old format. Run: rm -rf data && "
                 "python3 vignettes.py")
    if data.get("mock"):
        sys.exit("These are MOCK pools; this check needs the real pools.")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set.")
    pool, rules, splits = data["pool"], data["rules"], data["splits"]
    items = pick_items(pool, splits["ops"])
    rest = sorted(set(splits["ops"]) - set(items))
    random.Random(C.MASTER_SEED + 98).shuffle(rest)
    by_rule = defaultdict(list)
    for i in rest:
        by_rule[pool[i]["rule_id"]].append(i)
    init, r = [], 0
    while len(init) < C.MEMORY_WINDOW and any(by_rule.values()):
        for rid in sorted(by_rule):
            if by_rule[rid] and len(init) < C.MEMORY_WINDOW:
                init.append(by_rule[rid].pop())
        r += 1
    mem_own = [engine.substantive_entry(pool[i], pool[i]["gold"],
                                        pool[i]["gold_reasoning"],
                                        qa="QA audit: correct.") for i in init]
    mem_note = [engine.outcome_note(pool[i], pool[i]["gold"]) for i in init]
    covered = {pool[i]["rule_id"] for i in init}
    worker = engine.worker_system("novice", "baseline")
    arms = {
        "M0 empty memory": worker + "\n\nYour recent cases:\nNo prior cases.",
        "M1 own cases + QA": worker + "\n\nYour recent cases:\n"
                             + engine.memory_digest(mem_own),
        "M2 tool notes": worker + "\n\nYour recent cases:\n"
                         + engine.memory_digest(mem_note),
        "M3 rulebook given": worker + "\n\nSite operating rules:\n"
                             + engine.rulebook_text(rules),
    }
    agents.install_clean_exit()
    agents.keep_awake()
    budget = agents.Budget()
    llm = agents.LLM(budget)
    hit = {a: defaultdict(list) for a in arms}
    generic = {a: [] for a in arms}
    hit_cov = {a: [] for a in arms}
    chosen = {a: Counter() for a in arms}
    for arm, system in arms.items():
        for vid in items:
            v = pool[vid]
            out = llm.call_tool(C.WORKER_MODEL, [{"type": "text", "text": system}],
                                [{"role": "user", "content": engine.vign_text(v)}],
                                agents.RESOLVE_TOOL, C.MAX_TOKENS_RESOLUTION,
                                fallback={"chosen": None})
            ok = out.get("chosen") == v["gold"]
            chosen[arm][out.get("chosen") or "none"] += 1
            hit[arm][v["family"]].append(ok)
            generic[arm].append(out.get("chosen") == v["generic"])
            if v["rule_id"] in covered:
                hit_cov[arm].append(ok)
        print(f"[check] {arm}: done", flush=True)

    n = len(items)
    print(f"\nItems: {n}; rules covered by the 30 memory cases: "
          f"{len(covered)} of {len(rules)} "
          f"({sum(pool[i]['rule_id'] in covered for i in items)} items on covered rules)")
    print(f"{'arm':20s} {'correct':>8s} {'generic':>8s} {'on covered':>11s}  "
          + "  ".join(f[:4] for f in C.FAMILIES))
    acc = {}
    for arm in arms:
        allv = [x for f in C.FAMILIES for x in hit[arm][f]]
        acc[arm] = sum(allv) / len(allv)
        cov = sum(hit_cov[arm]) / max(1, len(hit_cov[arm]))
        fams = "  ".join(f"{sum(hit[arm][f])/max(1, len(hit[arm][f])):.0%}".rjust(4)
                         for f in C.FAMILIES)
        print(f"{arm:20s} {acc[arm]:8.0%} {sum(generic[arm])/n:8.0%} {cov:11.0%}  {fams}")
    gold_letters = Counter(pool[i]["gold"] for i in items)
    print("\nLetters (position bias check):")
    print(f"  {'gold of test items':20s} "
          + "  ".join(f"{k} {gold_letters[k]:3d}" for k in "ABCD"))
    for arm in arms:
        extra = f"  none {chosen[arm]['none']}" if chosen[arm]["none"] else ""
        print(f"  {arm:20s} " + "  ".join(f"{k} {chosen[arm][k]:3d}" for k in "ABCD")
              + extra)
    m0, m1, m2, m3 =(acc["M0 empty memory"], acc["M1 own cases + QA"],
                      acc["M2 tool notes"], acc["M3 rulebook given"])
    print("\nCriteria:")
    print(f"  solvable with rules   M3 >= 85%:          {m3:.0%}  {'OK' if m3 >= 0.85 else 'NOT MET'}")
    print(f"  headroom              M0 <= 60%:          {m0:.0%}  {'OK' if m0 <= 0.60 else 'NOT MET'}")
    print(f"  memory teaches        M1 - M0 >= 15 pp:   {100*(m1-m0):+.0f} pp  {'OK' if m1 - m0 >= 0.15 else 'NOT MET'}")
    print(f"  (info) reasons vs. notes  M1 - M2:        {100*(m1-m2):+.0f} pp")
    print(f"\nCost: {budget.summary()}")


if __name__ == "__main__":
    main()
