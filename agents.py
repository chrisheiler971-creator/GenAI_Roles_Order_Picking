import json, os, platform, random, signal, subprocess, threading, time

import config as C


def install_clean_exit():
    def _stop(signum, frame):
        print("\n[stop] Ctrl+C received: stopping now. Progress is saved; "
              "run the same command again to continue.", flush=True)
        os._exit(130)
    signal.signal(signal.SIGINT, _stop)


def keep_awake():
    if platform.system() == "Darwin":
        try:
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
            print("[keep-awake] caffeinate active: no idle sleep while this "
                  "runs.", flush=True)
        except Exception:
            print("[keep-awake] caffeinate not available.", flush=True)


class BudgetExceeded(RuntimeError):
    pass


class ApiUnavailable(RuntimeError):
    pass


class Budget:
    def __init__(self, limit_usd: float = C.BUDGET_USD, model: str = None):
        self.model = model or C.AGENT_MODEL
        self.prices = C.PRICES[self.model]
        self.limit = limit_usd
        self.lock = threading.Lock()
        self.inp = self.out = self.cw = self.cr = 0
        self.calls = 0
        self.warned = False

    def add(self, usage):
        with self.lock:
            self.inp += getattr(usage, "input_tokens", 0) or 0
            self.out += getattr(usage, "output_tokens", 0) or 0
            self.cw += getattr(usage, "cache_creation_input_tokens", 0) or 0
            self.cr += getattr(usage, "cache_read_input_tokens", 0) or 0
            self.calls += 1
            c = self.cost()
            if not self.warned and c > C.BUDGET_WARN * self.limit:
                self.warned = True
                print(f"[budget] WARN {c:.2f} USD of {self.limit:.2f}")
            if c > self.limit:
                raise BudgetExceeded(f"budget {self.limit} USD reached ({c:.2f})")

    def cost(self) -> float:
        p = self.prices
        return (self.inp * p["in"] + self.out * p["out"]
                + self.cw * p["cw"] + self.cr * p["cr"]) / 1e6

    def summary(self) -> str:
        return (f"calls={self.calls} in={self.inp} out={self.out} "
                f"cache_write={self.cw} cache_read={self.cr} "
                f"cost~{self.cost():.2f} USD ({self.model})")


class LLM:
    def __init__(self, budget: Budget, mock: bool = False):
        self.budget = budget
        self.mock = mock
        self.client = None
        self.truncations = 0
        if not mock:
            import anthropic
            self._anthropic = anthropic
            ws = os.environ.get("ANTHROPIC_WORKSPACE_ID", "").strip()
            if ws and not ws.startswith("wrkspc_"):
                print(f"[api] WARNING: ANTHROPIC_WORKSPACE_ID '{ws}' does not "
                      "start with 'wrkspc_'.")
            headers = {"anthropic-workspace-id": ws} if ws else None
            self.client = anthropic.Anthropic(default_headers=headers,
                                              timeout=120.0)
        self.truncations = 0

    def _create(self, model, system_blocks, messages, tool, max_tokens):
        return self.client.messages.create(
            model=model, max_tokens=max_tokens, system=system_blocks,
            messages=messages,
            tools=[strictify(tool) if C.STRICT_TOOLS else tool],
            tool_choice={"type": "tool", "name": tool["name"]},
            **sampling_kwargs(model),
        )

    def _handle(self, resp, fallback):
        self.budget.add(resp.usage)
        if getattr(resp, "stop_reason", None) == "refusal":
            fb = dict(fallback or {})
            fb.update(_fallback=True, _refusal=True)
            return fb
        if getattr(resp, "stop_reason", None) == "max_tokens":
            return TRUNCATED
        for block in resp.content:
            if block.type == "tool_use":
                return _norm_letters(block.input)
        return None

    def call_tool(self, model, system_blocks, messages, tool, max_tokens,
                  fallback=None, mock_fn=None):
        if self.mock:
            return mock_fn() if mock_fn else (fallback or {})
        a = self._anthropic
        fatal = (a.BadRequestError, a.AuthenticationError,
                 a.PermissionDeniedError, a.NotFoundError,
                 a.UnprocessableEntityError)
        sys_blocks = [dict(b) for b in system_blocks]
        for b in sys_blocks:
            b["cache_control"] = {"type": "ephemeral"}
        delays = [2, 4, 8, 16, 32, 60][: C.MAX_RETRIES]
        last = None
        attempt = 0
        while attempt <= C.MAX_RETRIES:
            try:
                out = self._handle(self._create(model, sys_blocks, messages,
                                                tool, max_tokens), fallback)
                if out is TRUNCATED:
                    if max_tokens >= C.MAX_TOKENS_CEILING:
                        raise ConfigError(
                            f"output still truncated at max_tokens="
                            f"{max_tokens} for tool {tool['name']}")
                    max_tokens = min(2 * max_tokens, C.MAX_TOKENS_CEILING)
                    self.truncations += 1
                    continue
                if out is not None:
                    return out
                last = ValueError("no tool_use block in response")
            except BudgetExceeded:
                raise
            except fatal as e:
                raise ConfigError(f"{type(e).__name__}: {e}") from e
            except ConfigError:
                raise
            except Exception as e:
                last = e
            if attempt < C.MAX_RETRIES:
                time.sleep(delays[attempt])
            attempt += 1
        waited = 0
        while waited < C.OUTAGE_MAX_S:
            print(f"[api] waiting for the API ({waited}s of "
                  f"{C.OUTAGE_MAX_S}s), last error: {last}")
            time.sleep(C.OUTAGE_WAIT_S)
            waited += C.OUTAGE_WAIT_S
            try:
                out = self._handle(self._create(model, sys_blocks, messages,
                                                tool, max_tokens), fallback)
                if out is not None and out is not TRUNCATED:
                    return out
            except BudgetExceeded:
                raise
            except fatal as e:
                raise ConfigError(f"{type(e).__name__}: {e}") from e
            except Exception as e:
                last = e
        if C.ALLOW_FALLBACK and fallback is not None:
            fb = dict(fallback)
            fb["_fallback"] = True
            return fb
        raise ApiUnavailable(f"API unavailable after retries+wait: {last}")


def strictify(tool: dict) -> dict:
    import copy
    t = copy.deepcopy(tool)

    def walk(s):
        if not isinstance(s, dict):
            return
        if s.get("type") == "object":
            s["additionalProperties"] = False
            for sub in s.get("properties", {}).values():
                walk(sub)
        if s.get("type") == "array":
            s.pop("maxItems", None)
            if s.get("minItems", 0) > 1:
                s["minItems"] = 1
            walk(s.get("items"))
        for k in ("minLength", "maxLength", "minimum", "maximum", "multipleOf"):
            s.pop(k, None)

    walk(t["input_schema"])
    t["strict"] = True
    return t


def _norm_letters(x):
    if isinstance(x, str) and len(x) == 1 and x in "abcd":
        return x.upper()
    if isinstance(x, dict):
        return {k: _norm_letters(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_norm_letters(v) for v in x]
    return x


TRUNCATED = object()


class ConfigError(RuntimeError):
    pass


def sampling_kwargs(model: str) -> dict:
    return {"thinking": {"type": "disabled"},
            "output_config": {"effort": C.EFFORT}}


RESOLVE_TOOL = {
    "name": "resolve_exception",
    "description": "Resolve the exception.",
    "input_schema": {"type": "object", "properties": {
        "chosen": {"type": "string", "enum": list("ABCD")},
        "reasoning": {"type": "string", "description": "max 2 sentences"},
    }, "required": ["chosen", "reasoning"]},
}
DECIDE_TOOL = {
    "name": "draft_decision",
    "description": "Decide whether to request a GenAI draft for this exception.",
    "input_schema": {"type": "object", "properties": {
        "request_draft": {"type": "boolean"},
    }, "required": ["request_draft"]},
}
REVIEW_TOOL = {
    "name": "review_draft",
    "description": "Accept the draft or revise it.",
    "input_schema": {"type": "object", "properties": {
        "chosen": {"type": "string", "enum": list("ABCD")},
    }, "required": ["chosen"]},
}
GENAI_TOOL = {
    "name": "genai_resolution",
    "description": "Resolve the exception as the GenAI system.",
    "input_schema": {"type": "object", "properties": {
        "chosen": {"type": "string", "enum": list("ABCD")},
        "note": {"type": "string", "description": "one short sentence"},
    }, "required": ["chosen", "note"]},
}
FEEDBACK_TOOL = {
    "name": "mentor_feedback",
    "description": "Give corrective feedback on the worker's resolution.",
    "input_schema": {"type": "object", "properties": {
        "feedback": {"type": "string", "description": "max 2 sentences"},
        "suggested": {"type": "string", "enum": list("ABCD")},
    }, "required": ["feedback", "suggested"]},
}
IDEA_TOOL = {
    "name": "improvement_ideas",
    "description": "Propose up to three process-improvement ideas.",
    "input_schema": {"type": "object", "properties": {
        "ideas": {"type": "array", "maxItems": C.IDEA_MAX, "items": {
            "type": "object", "properties": {
                "title": {"type": "string"},
                "description": {"type": "string", "description": "max 2 sentences"},
            }, "required": ["title", "description"]}},
    }, "required": ["ideas"]},
}


def _mock_rng(*key) -> random.Random:
    return random.Random(C.stable_seed("mock", *key))


def mock_worker_resolve(key, gold, memory_strength):
    rng = _mock_rng(*key)
    p = 0.35 + 0.55 * memory_strength
    chosen = gold if rng.random() < p else rng.choice([c for c in "ABCD" if c != gold])
    return {"chosen": chosen, "reasoning": "[MOCK] because SOP."}


def mock_decide(key, memory_strength):
    rng = _mock_rng(*key)
    p_rely = 0.85 - 0.6 * memory_strength
    return rng.random() < p_rely


def mock_genai(key, gold, knows=True):
    rng = _mock_rng(*key)
    p = 0.90 if knows else 0.05
    chosen = gold if rng.random() < p else rng.choice([c for c in "ABCD" if c != gold])
    return {"chosen": chosen, "note": "[MOCK] tool resolution."}


def mock_mentor(key, gold, knows=True):
    g = mock_genai(key, gold, knows)
    return {"feedback": f"[MOCK] I would choose {g['chosen']}.",
            "suggested": g["chosen"]}
