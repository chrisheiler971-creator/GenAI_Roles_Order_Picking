import os, sys, time

import config as C
import agents


def main():
    import anthropic
    print(f"anthropic SDK: {anthropic.__version__} | model: {C.AGENT_MODEL}")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ERROR: ANTHROPIC_API_KEY is not set.\n"
                 "Run this in the terminal first:\n"
                 "  export ANTHROPIC_API_KEY='sk-ant-...'")
    ws = os.environ.get("ANTHROPIC_WORKSPACE_ID", "")
    print(f"workspace id: {ws if ws else '(none set; only needed for keys without a workspace)'}")
    budget = agents.Budget()
    llm = agents.LLM(budget)

    t0 = time.time()
    try:
        out = llm.call_tool(
            C.WORKER_MODEL, [{"type": "text", "text": "You are a test agent."}],
            [{"role": "user", "content": "Situation: a bin shows 3 units, the "
              "shelf holds 1.\nOptions:\nA: ship anyway\nB: recount and "
              "correct stock\nC: cancel the order\nD: ignore it"}],
            agents.RESOLVE_TOOL, C.MAX_TOKENS_RESOLUTION, fallback=None)
    except agents.ConfigError as e:
        sys.exit(f"ERROR (configuration): {e}")
    print(f"[tool call] ok in {time.time()-t0:.1f}s -> {out}")

    client = llm.client
    note = ("Case note: inventory discrepancy at bin A-17, chose recount and "
            "relabel per SOP because counts disagreed. ")
    for label, reps in (("~1200 tok", 50), ("~5000 tok", 210)):
        blocks = [{"type": "text", "text": "You are an order picker test agent.",
                   "cache_control": {"type": "ephemeral"}},
                  {"type": "text", "text": "Your recent cases:\n" + note * reps,
                   "cache_control": {"type": "ephemeral"}}]
        res = []
        for k in (1, 2):
            r = client.messages.create(
                model=C.WORKER_MODEL, max_tokens=50, system=blocks,
                messages=[{"role": "user", "content": "Reply with OK."}],
                **agents.sampling_kwargs(C.WORKER_MODEL))
            budget.add(r.usage)
            u = r.usage
            res.append(u)
            print(f"[cache {label} / call {k}] input={u.input_tokens} "
                  f"cache_write={u.cache_creation_input_tokens or 0} "
                  f"cache_read={u.cache_read_input_tokens or 0}")
        hit = (res[1].cache_read_input_tokens or 0) > 0
        print(f"  -> caching at {label}: {'WORKS' if hit else 'does NOT work'}")
    print(f"\ncost of this check: {budget.summary()}")
    print("Done.")


if __name__ == "__main__":
    main()
