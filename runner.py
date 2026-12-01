import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import config as C
from agents import (LLM, Budget, BudgetExceeded, ApiUnavailable, ConfigError,
                    keep_awake, install_clean_exit)
import engine
import vignettes


def load_pools(mock: bool) -> dict:
    p = C.Paths().pools
    if not os.path.exists(p):
        print("[pools] building vignette pools...")
        if mock:
            pool, rules = vignettes.mock_pool(), vignettes.mock_rules()
        else:
            pool, rules = vignettes.generate_pool(LLM(Budget()))
        data = {"version": vignettes.POOL_VERSION, "pool": pool, "rules": rules,
                "splits": vignettes.splits(pool), "mock": mock}
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        vignettes.audit_sample(pool, rules)
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("version") != vignettes.POOL_VERSION or "rules" not in data:
        sys.exit("[pools] ERROR: data/pools.json has an old format (no site "
                 "rulebook). Delete the data folder (rm -rf data) and run "
                 "python3 vignettes.py again.")
    if data.get("mock") and not mock:
        sys.exit("[pools] ERROR: existing pools are MOCK pools. Delete "
                 f"{p} before a real run.")
    return data


def run_paths(role: str, rep: int):
    d = C.Paths().runs
    os.makedirs(d, exist_ok=True)
    base = os.path.join(d, f"{role}_rep{rep:03d}")
    return base + ".events.jsonl", base + ".state.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--roles", nargs="+", default=C.ROLES, choices=C.ROLES)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget", type=float, default=C.BUDGET_USD)
    ap.add_argument("--capability", choices=C.CAPABILITIES, default=None)
    args = ap.parse_args()
    if args.capability:
        C.CAPABILITY = args.capability

    if not args.mock and not C.PRICES_CONFIRMED:
        print("[budget] WARNING: placeholder token prices in config.py. "
              "Verify against the current Anthropic price list and set "
              "PRICES_CONFIRMED = True. The budget guard uses these prices.")
    if not args.mock and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set.")

    install_clean_exit()
    _guard_against_mixing(args.mock)
    if not args.mock:
        keep_awake()
    n_reps = args.reps or (2 if args.pilot else C.N_REPLICATIONS)
    pools = load_pools(args.mock)
    for rep in range(n_reps):
        engine.load_or_build_scenario(rep, pools)

    budget = Budget(limit_usd=args.budget)
    llm = LLM(budget, mock=args.mock)
    jobs = [(role, rep) for rep in range(n_reps) for role in args.roles]
    done = [j for j in jobs if _finished(*j)]
    todo = [j for j in jobs if j not in done]
    print(f"[runner] capability: {C.CAPABILITY} (GenAI rules: "
          f"{len(engine.genai_rules(pools['rules']))} of {len(pools['rules'])}); "
          f"runs in {C.Paths().runs}")
    print(f"[runner] {len(done)} runs already complete, {len(todo)} to go "
          f"({'MOCK' if args.mock else 'REAL'}).")
    t0, failed = time.time(), []

    def work(job):
        role, rep = job
        logp, statep = run_paths(role, rep)
        for attempt in range(C.FALLBACK_MAX_REPEATS + 1):
            engine.run_one(role, rep, pools, llm, logp, statep)
            share = _fallback_share(logp)
            if share <= C.FALLBACK_SHARE_MAX:
                return job
            print(f"[repeat] {role} rep{rep:03d}: fallback share "
                  f"{share:.1%} > {C.FALLBACK_SHARE_MAX:.0%}; run repeated")
            os.replace(logp, logp + f".rejected{attempt}")
            if os.path.exists(statep):
                os.remove(statep)
        raise ApiUnavailable(
            f"{role} rep{rep:03d}: fallback share stayed above the threshold "
            f"after {C.FALLBACK_MAX_REPEATS} repeats")

    try:
        if args.workers > 1 and len(todo) > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(work, j): j for j in todo}
                for fu in as_completed(futs):
                    j = futs[fu]
                    try:
                        fu.result()
                        print(f"[done] {j[0]} rep{j[1]:03d} | {budget.summary()}")
                    except (BudgetExceeded, ApiUnavailable, ConfigError) as e:
                        failed.append((j, str(e)))
                        for other in futs:
                            other.cancel()
                        raise
        else:
            for j in todo:
                work(j)
                print(f"[done] {j[0]} rep{j[1]:03d} | {budget.summary()}")
    except BudgetExceeded as e:
        print(f"[STOP] {e}. All completed shifts are checkpointed; rerun the "
              "same command to resume after raising --budget.")
    except ApiUnavailable as e:
        print(f"[STOP] {e}. State is checkpointed; rerun the same command to "
              "resume.")
    except ConfigError as e:
        print(f"[STOP] configuration error, retrying cannot help:\n  {e}\n"
              "Nothing was corrupted.")
        sys.exit(2)
    print(f"[runner] finished in {time.time()-t0:.0f}s | {budget.summary()}")
    if failed:
        sys.exit(1)


def _guard_against_mixing(mock: bool) -> None:
    d = C.Paths().runs
    if not os.path.isdir(d):
        return
    bad = []
    for name in sorted(os.listdir(d)):
        if not name.endswith(".state.json"):
            continue
        with open(os.path.join(d, name), encoding="utf-8") as f:
            st = json.load(f)
        if mock:
            if st.get("mock") is False:
                bad.append(name)
        elif st.get("mock") is not False or st.get("model") != C.AGENT_MODEL:
            bad.append(name)
        if st.get("capability") != C.CAPABILITY:
            bad.append(name)
    if bad:
        bad = sorted(set(bad))
        kind = ("real or other-design" if mock else
                "mock-mode, other-model, or other-design")
        arch = f"{d}_archive_{time.strftime('%Y%m%d_%H%M')}"
        sys.exit(f"[runner] STOP: {len(bad)} {kind} run files found in {d} "
                 f"(e.g. {bad[0]}). Mixing would corrupt the data.\n"
                 "Move them aside (nothing is deleted, pools stay) with:\n"
                 f"  mv {d} {arch}\n"
                 "then start again.")


def _fallback_share(logp: str) -> float:
    n = fb = 0
    with open(logp, encoding="utf-8") as f:
        for line in f:
            ev = json.loads(line)
            if ev.get("type") in ("exception", "probe", "ideas"):
                n += 1
                fb += int(bool(ev.get("fallback")))
    return fb / n if n else 0.0


def _finished(role: str, rep: int) -> bool:
    _, statep = run_paths(role, rep)
    if not os.path.exists(statep):
        return False
    with open(statep, encoding="utf-8") as f:
        return json.load(f).get("completed_shift", 0) >= C.SHIFTS


if __name__ == "__main__":
    main()
