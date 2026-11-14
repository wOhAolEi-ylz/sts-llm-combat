"""Decision policies shared by card rewards and combat.

Every policy answers choose(decision_type, state, options, teacher_choice) with
(index, info). decision_type is "card_reward" or "combat". The LLM talks to any
OpenAI-compatible /chat/completions server (vLLM, llama.cpp, Ollama, ...) and falls back to
the teacher's choice if the reply is unusable.
"""
import json
import random
import sys
import time
import urllib.error
import urllib.request

import combat_prompts
import prompts

PROMPT_BUILDERS = {
    "card_reward": prompts.card_reward_messages,
    "combat": combat_prompts.combat_messages,
}


class TeacherPolicy:
    name = "teacher"
    needs_teacher = True

    def choose(self, decision_type, state, options, teacher_choice):
        return teacher_choice, {}


class RandomPolicy:
    name = "random"
    needs_teacher = False

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def choose(self, decision_type, state, options, teacher_choice):
        return self.rng.randrange(len(options)), {}


class EndTurnPolicy:
    """Combat baseline that never plays a card (also used to test the death/reload path)."""
    name = "end_turn"
    needs_teacher = False

    def choose(self, decision_type, state, options, teacher_choice):
        for i, o in enumerate(options):
            if o.get("kind") == "end":
                return i, {}
        return len(options) - 1, {}


class EpsilonTeacherPolicy:
    """Teacher with probability 1-eps, uniform random otherwise."""
    name = "eps_teacher"
    needs_teacher = True

    def __init__(self, eps, seed=None):
        self.eps = eps
        self.rng = random.Random(seed)

    def choose(self, decision_type, state, options, teacher_choice):
        if teacher_choice is None or self.rng.random() < self.eps:
            return self.rng.randrange(len(options)), {"explored": True}
        return teacher_choice, {"explored": False}


class LLMPolicy:
    name = "llm"
    needs_teacher = False   # the teacher is computed lazily, only for fallbacks

    def __init__(self, base_url, model, temperature=0.0, max_tokens=8, cot=False,
                 extra_body=None, timeout=60.0, api_key="EMPTY"):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cot = cot
        self.extra_body = extra_body or {}
        self.timeout = timeout
        self.api_key = api_key

    def _complete(self, messages):
        body = {"model": self.model, "messages": messages,
                "temperature": self.temperature, "max_tokens": self.max_tokens}
        body.update(self.extra_body)
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"].get("content") or ""

    def choose(self, decision_type, state, options, teacher_choice):
        messages = PROMPT_BUILDERS[decision_type](state, options, cot=self.cot)
        t0 = time.time()
        info = {"llm_raw": None, "fallback": False}
        try:
            info["llm_raw"] = self._complete(messages)
            idx = prompts.parse_choice(info["llm_raw"], len(options))
        except (urllib.error.URLError, OSError, KeyError, IndexError, ValueError) as e:
            info["error"] = "%s: %s" % (type(e).__name__, e)
            print("[agent] LLM call failed: %s" % info["error"], file=sys.stderr)
            idx = None
        info["latency_s"] = round(time.time() - t0, 3)
        if idx is None:
            info["fallback"] = True
            idx = teacher_choice   # may be None: the handler then asks the teacher
        return idx, info


def make_policy(name, args):
    if name == "teacher":
        return TeacherPolicy()
    if name == "random":
        return RandomPolicy(args.policy_seed)
    if name == "end_turn":
        return EndTurnPolicy()
    if name == "eps_teacher":
        return EpsilonTeacherPolicy(args.eps, args.policy_seed)
    if name == "llm":
        extra = json.loads(args.llm_extra) if args.llm_extra else {}
        if args.no_think:   # Qwen3 chat templates think by default; vLLM accepts this switch
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        max_tokens = args.max_tokens or (512 if args.cot else 8)
        return LLMPolicy(args.llm_url, args.llm_model, temperature=args.temperature,
                         max_tokens=max_tokens, cot=args.cot, extra_body=extra)
    raise ValueError("unknown policy %r" % name)
