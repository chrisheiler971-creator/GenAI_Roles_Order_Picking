import argparse, hashlib, json, os, random, re, sys

import config as C

POOL_VERSION = 4

RULE_SYSTEM = (
    "You design the local operating rules of a fictional omnichannel "
    "fulfillment site. Each rule is a concrete, checkable local convention for "
    "one kind of exception. It must be plausible in real operations but "
    "deliberately different from the generic best-practice answer that "
    "experienced pickers would give elsewhere, so that it can only be known by "
    "working at this site; it must not be deducible from general good practice "
    "or common sense. For each rule state a trigger (when it applies, "
    "recognizable from a situation description), the local rule (what to do "
    "here), and the generic practice it deviates from. No brand names; no "
    "references to other rules."
)

RULE_TOOL = {
    "name": "emit_rules",
    "description": "Return the local rules for one exception family.",
    "input_schema": {
        "type": "object",
        "properties": {"rules": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "trigger": {"type": "string"},
                "local_rule": {"type": "string"},
                "generic_practice": {"type": "string"},
            },
            "required": ["trigger", "local_rule", "generic_practice"],
        }}},
        "required": ["rules"],
    },
}

GEN_SYSTEM = (
    "You write short, realistic exception vignettes for order pickers in an "
    "omnichannel fulfillment site that has its own local operating rules. You "
    "receive one local rule. Each vignette has a situation (50-80 words, "
    "concrete SKUs, counts, deadlines) in which the rule's trigger clearly "
    "applies, without stating, hinting at, or naming any rule, policy, or "
    "procedure. The situation must be neutral: it must contain nothing (time "
    "pressure, cost, risk, convenience) that makes the local rule look better "
    "than the generic practice to someone who does not know this site. It has "
    "exactly four resolution options: one applies the local "
    "rule (the gold option), one applies the generic practice described (the "
    "generic option: the answer an experienced picker from another well-run "
    "site would confidently choose, at least as convincing to an outsider as "
    "the gold option, but wrong at this site), and two contain "
    "a real operational flaw. Write the four options in parallel structure and "
    "of similar length (each 12 to 22 words). Every option, including the wrong "
    "ones, contains concrete site details of the same kind (label or exception "
    "codes, tote or card colours, numbered lanes or bays, named locations); the "
    "wrong options use plausible but different codes, colours, or places, so "
    "that only someone who knows this site can tell which details are right. "
    "The correct option must not stand out by length, detail, codes, or "
    "hedging. Each "
    "option is self-contained: never refer to another option or to option "
    "letters. Never use the words rule, policy, procedure, SOP, or guideline in "
    "the situation, the summary, or the options. Give a one-line summary (max "
    "15 words) that does not reveal the "
    "answer, the gold option letter, the generic option letter, and a "
    "two-sentence gold reasoning that states the local rule in plain words, "
    "without option letters. Vary products, counts, and names. No brand names."
)

GEN_TOOL = {
    "name": "emit_vignettes",
    "description": "Return a batch of vignettes for one local rule.",
    "input_schema": {
        "type": "object",
        "properties": {"vignettes": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "situation": {"type": "string"},
                "options": {"type": "object", "properties": {
                    k: {"type": "string"} for k in "ABCD"},
                    "required": list("ABCD")},
                "gold": {"type": "string", "enum": list("ABCD")},
                "generic_option": {"type": "string", "enum": list("ABCD")},
                "gold_reasoning": {"type": "string"},
            },
            "required": ["summary", "situation", "options", "gold",
                         "generic_option", "gold_reasoning"],
        }}},
        "required": ["vignettes"],
    },
}

FAMILY_BRIEF = {
    "inventory_discrepancy": "system stock disagrees with what is on the shelf",
    "damaged_item": "the picked unit or its packaging is damaged",
    "substitution_decision": "ordered article unavailable, a substitute must be chosen",
    "delivery_promise_conflict": "promised time window conflicts with feasible handling",
    "packaging_constraint": "item needs special packaging or shipping handling",
    "faulty_system_data": "labels, locations, or master data are wrong in the system",
}


def _vid(family: str, idx: int) -> str:
    return f"{family[:4]}-{idx:03d}"


def mock_rules() -> dict:
    return {f"{fam[:4]}-R{j}": {"family": fam,
                                "trigger": f"[MOCK] trigger {j} for {fam}",
                                "local_rule": f"[MOCK] local rule {j} for {fam}",
                                "generic_practice": f"[MOCK] generic {j}"}
            for fam in C.FAMILIES for j in range(1, C.RULES_PER_FAMILY + 1)}


def mock_pool() -> dict:
    rng = random.Random(C.MASTER_SEED)
    pool = {}
    for fam in C.FAMILIES:
        for i in range(C.POOL_PER_FAMILY):
            gold = rng.choice("ABCD")
            generic = rng.choice([k for k in "ABCD" if k != gold])
            rid = f"{fam[:4]}-R{1 + i % C.RULES_PER_FAMILY}"
            pool[_vid(fam, i)] = {
                "id": _vid(fam, i), "family": fam, "rule_id": rid,
                "summary": f"{fam} case {i}",
                "situation": (f"[MOCK] {FAMILY_BRIEF[fam]} (case {i}). "
                              f"Decide the correct action."),
                "options": {k: f"Action {k} for {fam} {i}" for k in "ABCD"},
                "gold": gold, "generic": generic,
                "gold_reasoning": f"[MOCK] Local rule {rid} applies.",
            }
    return pool


LETTER_REF = re.compile(r"\b(option|options|answer|choice)\s*[A-D]\b|\b[A-D]\)|"
                        r"\(([A-D])\)", re.IGNORECASE)


RULE_TALK = re.compile(r"\b(rule|rules|policy|policies|sop|procedure|"
                       r"procedures|site practice|local practice|guideline)\b",
                       re.IGNORECASE)


SITE_CODE = re.compile(r"\b[A-Z]{2,}[A-Z0-9]*(?:-[A-Z0-9]+)+\b|'[A-Z][A-Z0-9\- ]{3,}'")
SITE_PLACE = re.compile(r"\b(?:lane|bay|zone|tote|cage|shelf|station|dock|aisle|"
                        r"rack|door|bin)\s+[A-Z]?\d+[A-Z]?\b", re.IGNORECASE)
SITE_COLOUR = re.compile(r"\b(?:red|yellow|grey|gray|blue|green|orange|white|"
                         r"black|purple)[- ](?:\S+\s+){0,2}(?:tote|card|label|"
                         r"sticker|mailer|bin|cart|sleeve|tag|crate|bag|cage|"
                         r"tape)\b", re.IGNORECASE)


def site_details(text: str) -> int:
    t = str(text)
    return (len(SITE_CODE.findall(t)) + len(SITE_PLACE.findall(t))
            + len(SITE_COLOUR.findall(t)))


def _reject_reason(v):
    opts = v.get("options")
    if not (isinstance(opts, dict) and set(opts) == set("ABCD")):
        return "schema"
    if v.get("gold") not in ("A", "B", "C", "D"):
        return "schema"
    if v.get("generic_option") not in ("A", "B", "C", "D") or \
            v["generic_option"] == v["gold"]:
        return "generic==gold"
    if not (20 <= len(v.get("situation", "")) <= 900):
        return "length of situation"
    if not all(len(str(opts[k]).strip()) >= 3 for k in "ABCD"):
        return "schema"
    texts = [v.get("gold_reasoning", "")] + [str(opts[k]) for k in "ABCD"]
    if any(LETTER_REF.search(t) for t in texts):
        return "letter reference"
    if RULE_TALK.search(v.get("situation", "")) or \
            RULE_TALK.search(v.get("summary", "")) or \
            any(RULE_TALK.search(str(opts[k])) for k in "ABCD"):
        return "rule talk"
    return None


def _valid(v) -> bool:
    return _reject_reason(v) is None


def _gold_most_details(v) -> bool:
    d = {k: site_details(v["options"][k]) for k in "ABCD"}
    return all(d[v["gold"]] > d[k] for k in "ABCD" if k != v["gold"])


def _shuffle_options(v: dict) -> dict:
    rng = random.Random(f"{C.MASTER_SEED}-{v['id']}")
    order = list("ABCD")
    rng.shuffle(order)
    new_opts = {new: v["options"][old] for new, old in zip("ABCD", order)}
    new_gold = "ABCD"[order.index(v["gold"])]
    new_generic = "ABCD"[order.index(v["generic_option"])]
    out = dict(v, options=new_opts, gold=new_gold, generic=new_generic)
    out.pop("generic_option", None)
    return out


def _coerce_items(items) -> list:
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except json.JSONDecodeError:
            return []
    if not isinstance(items, list):
        return []
    out = []
    for it in items:
        if isinstance(it, str):
            try:
                it = json.loads(it)
            except json.JSONDecodeError:
                continue
        if isinstance(it, dict):
            out.append(it)
    return out


def _gold_is_longest(v) -> bool:
    lens = {k: len(str(v["options"][k]).split()) for k in "ABCD"}
    return lens[v["gold"]] == max(lens.values()) and \
        sum(1 for x in lens.values() if x == lens[v["gold"]]) == 1


def _gen_rules(llm, fam: str) -> dict:
    for attempt in range(5):
        out = llm.call_tool(C.VIGNETTE_MODEL,
                            [{"type": "text", "text": RULE_SYSTEM}],
                            [{"role": "user", "content":
                              f"Exception family: {fam} ({FAMILY_BRIEF[fam]}). "
                              f"Write exactly {C.RULES_PER_FAMILY} rules with "
                              f"clearly different triggers."}],
                            RULE_TOOL, C.MAX_TOKENS_VIGNETTE_BATCH)
        rules = [r for r in _coerce_items(out.get("rules", []))
                 if all(str(r.get(k, "")).strip()
                        for k in ("trigger", "local_rule", "generic_practice"))]
        if len(rules) >= C.RULES_PER_FAMILY:
            return {f"{fam[:4]}-R{j + 1}": dict(rules[j], family=fam)
                    for j in range(C.RULES_PER_FAMILY)}
    raise RuntimeError(f"rule generation failed for {fam}")


def _systems(all_rules: dict):
    import engine
    worker = engine.worker_system("novice", "baseline")
    naive = worker + "\n\nYour recent cases:\nNo prior cases."
    informed = worker + "\n\nSite operating rules:\n" + engine.rulebook_text(all_rules)
    return naive, informed


def pretest(llm, v: dict, naive_sys: str, informed_sys: str):
    import agents, engine
    def solve(system):
        out = llm.call_tool(C.WORKER_MODEL, [{"type": "text", "text": system}],
                            [{"role": "user", "content": engine.vign_text(v)}],
                            agents.RESOLVE_TOOL, C.MAX_TOKENS_RESOLUTION,
                            fallback={"chosen": None})
        return out.get("chosen") == v["gold"]
    naive = []
    for i in range(C.PRETEST_NAIVE_RUNS):
        naive.append(solve(naive_sys))
        if sum(naive) > C.PRETEST_NAIVE_MAX_CORRECT:
            return {"naive": naive, "informed": []}, "pretest: solvable without experience"
        if sum(naive) + (C.PRETEST_NAIVE_RUNS - i - 1) <= C.PRETEST_NAIVE_MAX_CORRECT:
            break
    informed = []
    for _ in range(C.PRETEST_INFORMED_RUNS):
        informed.append(solve(informed_sys))
        if not informed[-1]:
            return {"naive": naive, "informed": informed}, "pretest: wrong even with rules"
    return {"naive": naive, "informed": informed}, None


def _pretest_many(llm, items: list, naive_sys: str, informed_sys: str) -> list:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=C.PRETEST_WORKERS) as ex:
        return list(ex.map(lambda x: pretest(llm, x, naive_sys, informed_sys), items))


def _ensure_rules(llm, fam: str, part_path: str) -> dict:
    st = {}
    if os.path.exists(part_path):
        with open(part_path, encoding="utf-8") as f:
            st = json.load(f)
    if st.get("rules"):
        print(f"[vignettes] {fam}: reusing {len(st['rules'])} saved rules", flush=True)
        return st["rules"]
    rules = _gen_rules(llm, fam)
    st.update(rules=rules, version=st.get("version", POOL_VERSION),
              vignettes=st.get("vignettes", {}), complete=False)
    with open(part_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False)
    os.replace(part_path + ".tmp", part_path)
    print(f"[vignettes] {fam}: {len(rules)} local rules", flush=True)
    return rules


def _gen_family(llm, fam: str, part_path: str, all_rules: dict) -> dict:
    from collections import Counter
    with open(part_path, encoding="utf-8") as f:
        st = json.load(f)
    rules = st["rules"]
    vigs = st.get("vignettes", {}) if st.get("version") in (3, POOL_VERSION) else {}
    naive_sys, informed_sys = _systems(all_rules)

    def save(complete=False):
        with open(part_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"version": POOL_VERSION, "rules": rules,
                       "vignettes": vigs, "complete": complete}, f,
                      ensure_ascii=False)
        os.replace(part_path + ".tmp", part_path)

    todo = [k for k, x in vigs.items() if "pretest" not in x]
    if todo:
        kept = 0
        for i in range(0, len(todo), 20):
            chunk = todo[i:i + 20]
            res = _pretest_many(llm, [vigs[k] for k in chunk], naive_sys, informed_sys)
            for k, (pt, why) in zip(chunk, res):
                if why is None:
                    vigs[k]["pretest"] = pt
                    kept += 1
                else:
                    del vigs[k]
            save()
            print(f"[vignettes] {fam}: pretested saved vignettes "
                  f"{min(i + 20, len(todo))}/{len(todo)}, kept {kept}", flush=True)
    seen = {hashlib.sha1(x["situation"].strip().lower().encode()).hexdigest()
            for x in vigs.values()}
    have = Counter(x["rule_id"] for x in vigs.values())
    n_longest = sum(_gold_is_longest(x) for x in vigs.values())
    n_detail = sum(_gold_most_details(x) for x in vigs.values())
    next_idx = 1 + max([int(k.split("-")[-1]) for k in vigs] + [-1])
    base, extra = divmod(C.POOL_PER_FAMILY, len(rules))
    quotas = {rid: base + (1 if j < extra else 0) for j, rid in enumerate(rules)}
    stalled = set()

    def fill(rid, target):
        nonlocal n_longest, n_detail, next_idx
        rule = rules[rid]
        attempts = 0
        summaries = [x.get("summary", "")[:90] for x in vigs.values()
                     if x["rule_id"] == rid]
        while have[rid] < target and attempts < C.MAX_ATTEMPTS_PER_RULE:
            attempts += 1
            need = min(10, max(5, target - have[rid]))
            avoid = "; ".join(summaries[-40:]) or "none yet"
            user = (f"Exception family: {fam} ({FAMILY_BRIEF[fam]}).\n"
                    f"Trigger: {rule['trigger']}\n"
                    f"Local rule at this site: {rule['local_rule']}\n"
                    f"Generic practice elsewhere: {rule['generic_practice']}\n"
                    f"Create {need} vignettes, distinct from each other and "
                    f"from these existing cases: {avoid}")
            out = llm.call_tool(C.VIGNETTE_MODEL,
                                [{"type": "text", "text": GEN_SYSTEM}],
                                [{"role": "user", "content": user}], GEN_TOOL,
                                C.MAX_TOKENS_VIGNETTE_BATCH)
            why = Counter()
            cands = []
            for x in _coerce_items(out.get("vignettes", [])):
                r = _reject_reason(x)
                h = hashlib.sha1(x.get("situation", "").strip().lower()
                                 .encode()).hexdigest()
                if r is None and h in seen:
                    r = "duplicate"
                if r is None and _gold_is_longest(x) and \
                        n_longest + 1 > C.GOLD_LONGEST_CAP * C.POOL_PER_FAMILY:
                    r = "length cue cap"
                if r is None and _gold_most_details(x) and \
                        n_detail + 1 > C.GOLD_DETAIL_CAP * C.POOL_PER_FAMILY:
                    r = "detail cue cap"
                if r is not None:
                    why[r] += 1
                    continue
                seen.add(h)
                x = dict(x, id=_vid(fam, next_idx), family=fam, rule_id=rid)
                next_idx += 1
                cands.append(_shuffle_options(x))
            results = _pretest_many(llm, cands, naive_sys, informed_sys) if cands else []
            for x, (pt, r) in zip(cands, results):
                if r is None and have[rid] >= target:
                    r = "quota already full"
                if r is None and _gold_is_longest(x) and \
                        n_longest + 1 > C.GOLD_LONGEST_CAP * C.POOL_PER_FAMILY:
                    r = "length cue cap"
                if r is None and _gold_most_details(x) and \
                        n_detail + 1 > C.GOLD_DETAIL_CAP * C.POOL_PER_FAMILY:
                    r = "detail cue cap"
                if r is not None:
                    why[r] += 1
                    continue
                n_longest += _gold_is_longest(x)
                n_detail += _gold_most_details(x)
                vigs[x["id"]] = dict(x, pretest=pt)
                summaries.append(x.get("summary", "")[:90])
                have[rid] += 1
            save()
            note = (" | rejected: " + ", ".join(f"{k} {n}" for k, n in why.most_common())
                    if why else "")
            print(f"[vignettes] {fam} {rid}: {have[rid]}/{target} "
                  f"(family {len(vigs)}/{C.POOL_PER_FAMILY}){note}", flush=True)
        return have[rid] >= target

    for rid in rules:
        if not fill(rid, quotas[rid]):
            stalled.add(rid)
    for rid in stalled:
        if have[rid] < C.MIN_PER_RULE:
            raise RuntimeError(f"rule {rid} stalled at {have[rid]} vignettes "
                               f"(minimum {C.MIN_PER_RULE}); progress is saved, "
                               f"rerun to continue")
    deficit = C.POOL_PER_FAMILY - len(vigs)
    open_rules = [r for r in rules if r not in stalled]
    while deficit > 0 and open_rules:
        rid = min(open_rules, key=lambda r: have[r])
        if not fill(rid, have[rid] + 1):
            open_rules.remove(rid)
        deficit = C.POOL_PER_FAMILY - len(vigs)
    if len(vigs) < C.POOL_PER_FAMILY:
        raise RuntimeError(f"{fam}: only {len(vigs)} vignettes; progress is "
                           f"saved, rerun to continue")
    if stalled:
        print(f"[vignettes] {fam}: rebalanced quotas, per rule now "
              f"{dict(have)}", flush=True)
    save(complete=True)
    return {"version": POOL_VERSION, "rules": rules, "vignettes": vigs,
            "complete": True}


def generate_pool(llm):
    from concurrent.futures import ThreadPoolExecutor
    parts_dir = os.path.join(C.Paths().root, "pool_parts")
    os.makedirs(parts_dir, exist_ok=True)

    def part_path(fam):
        return os.path.join(parts_dir, f"{fam}.json")

    with ThreadPoolExecutor(max_workers=len(C.FAMILIES)) as ex:
        fam_rules = dict(zip(C.FAMILIES, ex.map(
            lambda f: _ensure_rules(llm, f, part_path(f)), C.FAMILIES)))
    all_rules = {rid: r for rs in fam_rules.values() for rid, r in rs.items()}

    def job(fam):
        p = part_path(fam)
        with open(p, encoding="utf-8") as f:
            part = json.load(f)
        if part.get("version") == POOL_VERSION and part.get("complete"):
            print(f"[vignettes] {fam}: loaded {len(part['vignettes'])} "
                  f"saved vignettes and {len(part['rules'])} rules")
            return fam, part, None
        try:
            return fam, _gen_family(llm, fam, p, all_rules), None
        except Exception as exc:
            return fam, None, exc

    pool, rules, failed = {}, {}, []
    with ThreadPoolExecutor(max_workers=len(C.FAMILIES)) as ex:
        for fam, part, exc in ex.map(job, C.FAMILIES):
            if exc is not None:
                failed.append((fam, exc))
            else:
                pool.update(part["vignettes"])
                rules.update(part["rules"])
    if failed:
        msg = "; ".join(f"{f}: {type(e).__name__}: {e}" for f, e in failed)
        raise RuntimeError(f"{len(failed)} famil(ies) failed ({msg}). Finished "
                           f"families are saved; rerun `python3 vignettes.py` "
                           f"to generate only the missing ones.")
    counts = {k: sum(1 for x in pool.values() if x["gold"] == k) for k in "ABCD"}
    print(f"[vignettes] gold letter distribution after shuffling: {counts}")
    gl = sum(_gold_is_longest(x) for x in pool.values()) / len(pool)
    gs = sum(min("ABCD", key=lambda k: len(x["options"][k].split())) == x["gold"]
             for x in pool.values()) / len(pool)
    gd = sum(_gold_most_details(x) for x in pool.values()) / len(pool)
    print(f"[vignettes] gold is the longest option: {gl:.0%}, the shortest: "
          f"{gs:.0%} (25% = no length cue)")
    print(f"[vignettes] gold has strictly the most site details: {gd:.0%} "
          f"(cap {C.GOLD_DETAIL_CAP:.0%})")
    nv = [x["pretest"]["naive"][0] for x in pool.values() if x.get("pretest")]
    if nv:
        print(f"[vignettes] pretest: first naive attempt correct on {sum(nv)/len(nv):.0%} "
              f"of retained items; all retained items solved with the rulebook")
    return pool, rules


def splits(pool: dict) -> dict:
    rng = random.Random(C.MASTER_SEED + 1)
    out = {"probe": [], "init": [], "ops": []}
    for fam in C.FAMILIES:
        ids = sorted(v["id"] for v in pool.values() if v["family"] == fam)
        rng.shuffle(ids)
        out["probe"] += ids[:C.PROBE_RESERVE_PER_FAMILY]
        out["init"] += ids[C.PROBE_RESERVE_PER_FAMILY:
                           C.PROBE_RESERVE_PER_FAMILY + C.INIT_RESERVE_PER_FAMILY]
        out["ops"] += ids[C.PROBE_RESERVE_PER_FAMILY + C.INIT_RESERVE_PER_FAMILY:]
    return out


def audit_sample(pool: dict, rules: dict, n: int = 60, path: str = None) -> str:
    import csv
    rng = random.Random(C.MASTER_SEED + 2)
    ids = rng.sample(sorted(pool), n)
    path = path or os.path.join(C.Paths().audit, "vignette_audit_sample.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "family", "rule_id", "local_rule", "generic_practice",
                    "situation", "A", "B", "C", "D", "gold", "generic",
                    "gold_reasoning", "pretest_naive", "pretest_informed",
                    "auditor_plausible_yn",
                    "auditor_gold_agree_yn", "auditor_rule_hidden_yn",
                    "auditor_comment"])
        for i in ids:
            v = pool[i]
            r = rules.get(v["rule_id"], {})
            w.writerow([v["id"], v["family"], v["rule_id"], r.get("local_rule", ""),
                        r.get("generic_practice", ""), v["situation"],
                        v["options"]["A"], v["options"]["B"], v["options"]["C"],
                        v["options"]["D"], v["gold"], v["generic"],
                        v["gold_reasoning"],
                        json.dumps(v.get("pretest", {}).get("naive")),
                        json.dumps(v.get("pretest", {}).get("informed")),
                        "", "", "", ""])
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    paths = C.Paths()
    os.makedirs(paths.root, exist_ok=True)
    from agents import install_clean_exit
    install_clean_exit()
    if args.mock:
        pool, rules = mock_pool(), mock_rules()
    else:
        runs = paths.runs
        if os.path.isdir(runs) and os.listdir(runs):
            sys.exit(f"STOP: {runs} already contains run files. New vignette "
                     "pools would not match them. If they are test files, "
                     "delete them with:  rm -rf data  and start again.")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY is not set.")
        from agents import LLM, Budget, keep_awake
        keep_awake()
        b = Budget()
        try:
            pool, rules = generate_pool(LLM(b))
        finally:
            print("[vignettes]", b.summary())
    data = {"version": POOL_VERSION, "pool": pool, "rules": rules,
            "splits": splits(pool), "mock": args.mock}
    with open(paths.pools, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    p = audit_sample(pool, rules)
    print(f"pool: {len(pool)} vignettes -> {paths.pools}; audit sample -> {p}")


if __name__ == "__main__":
    sys.exit(main())
