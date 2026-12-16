"""Decision models in lm-eval: models that, given a state and one typed `choice` question, return a probability per option
(System One / Decision Index style) instead of token log-probabilities.

lm-eval multiple-choice tasks send one loglikelihood request per answer option. ``DecisionLM`` groups the requests of one
document (task name, doc id) into a single decision and returns ``log P(option)`` as each option's loglikelihood, so
lm-eval's ``acc`` is the decision's argmax and ``brier_score`` / ``ece`` measure its calibration. ``acc_norm`` divides by the
option's length and is not meaningful for decision models (report ``acc``).

How a document becomes a decision (identical for every task and every backend; nothing is tuned per benchmark):
  * shared context (most tasks): state = the rendered prompt, options = the continuations (leading whitespace stripped),
    instructions = "Which option is the correct answer?"
  * per-option contexts with a shared continuation (Winogrande-style partial scoring): state = the sentence with the option
    position replaced by "_", options = the texts that differ between the contexts, instructions = "Which option correctly
    fills the blank?" (when the contexts do not differ only at their end, the options are the completed sentences instead)
  * the two instructions are the fixed ones of the Decision Index 0.3 public suite (MMLU-Pro / BBH and WinoGrande rows),
    used verbatim; for Korean text (the state contains Hangul) their Korean translations are used
    ("어느 선택지가 정답인가요?", "어느 선택지가 빈칸을 올바르게 채우나요?"). ``instruction=<text>`` replaces both.
  * options are keyed "1".."n" in the task's order; duplicate option texts are merged (they get the same probability)

Backends (``backend=``):
  * ``systemone``: ``POST {base_url}/v1/systemone`` with ``{"model", "state", "questions"}`` (the Decision Index ``http``
    wire format); reads ``answers[key]["probabilities"]``. Bearer token from ``DECISION_API_KEY`` if set. Several identical
    servers can be given as ``base_url=URL1|URL2``; requests are spread over them.
  * ``engine``: a Decision Index engine class run in-process, ``engine=module:Class`` plus its options
    (``engine(state, questions) -> (response, raw)``), e.g. the engines the Decision Index kit documents.
  * ``pointer``: a decoder with a pointer head (KRong-Decide release layout: a Hugging Face causal-LM checkpoint plus
    ``pointer_config.json`` and ``pointer_head.safetensors``); the request is rendered in the model's training layout
    ``[BOS]본문:\\n{state}\\n\\n질문: {instructions}\\n선택지:\\n({key}: {option}<|eot_id|>\\n)*<think>``.

A request that does not fit a backend's declared limit raises an error (nothing is truncated and no answer is invented).

    lm_eval --model decision --model_args backend=pointer,pretrained=PATH_OR_REPO --tasks decision_ko --batch_size 16
    lm_eval --model decision --model_args backend=systemone,base_url=http://127.0.0.1:8000,model=my-decider --tasks decision_en
"""
import json
import logging
import math
import os
import re
import urllib.request
from collections import OrderedDict
from typing import List, Tuple

from tqdm import tqdm

from lm_eval.api.model import LM
from lm_eval.api.registry import register_model


eval_logger = logging.getLogger(__name__)

# Decision Index 0.3 public suite instructions (verbatim) and their Korean translations
INSTR = {"en": "Which option is the correct answer?", "ko": "어느 선택지가 정답인가요?"}
INSTR_BLANK = {"en": "Which option correctly fills the blank?", "ko": "어느 선택지가 빈칸을 올바르게 채우나요?"}
INSTR_SENT = {"en": "Which of the following sentences makes the most sense?", "ko": "다음 중 가장 자연스러운 문장은 무엇인가요?"}
STATE_SENT = {"en": "Choose the most sensible completed sentence.", "ko": "가장 자연스럽게 완성된 문장을 고르세요."}
HANGUL = re.compile(r"[가-힣]")


REFUSAL_MARKERS = ("maximum context length", "context window", "too long", "options per choice", "exceeds", "strict")


class _SystemOne:
    """POST /v1/systemone. A request the server refuses for a declared capacity limit (HTTP 400/413/422 whose body mentions a
    capacity marker) is not answered: it gets equal probabilities (so, as for any tie in lm-eval, the first option is taken) and
    is counted in `refused`; other HTTP errors raise."""

    def __init__(self, base_url, model="", timeout=600, extra=None, concurrency=4, **_):
        import itertools, threading
        # several identical servers may be given as "url1|url2|..."; requests are spread over them round-robin
        self.urls = [u.rstrip("/") + "/v1/systemone" for u in str(base_url).split("|") if u]
        self._rr, self._lock = itertools.cycle(range(len(self.urls))), threading.Lock()
        self.model, self.timeout, self.conc = model, float(timeout), int(concurrency)
        self.extra = json.loads(extra) if isinstance(extra, str) and extra else (extra or {})
        self.key = os.environ.get("DECISION_API_KEY", "")
        self.refused = 0

    def _one(self, item):
        import urllib.error
        state, instr, opts = item
        q = {"type": "choice", "instructions": instr, "criteria": {str(i + 1): o for i, o in enumerate(opts)}}
        body = {"model": self.model, "state": state, "questions": {"answer": q}, **self.extra}
        with self._lock:
            url = self.urls[next(self._rr)]
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
                                     **({"Authorization": "Bearer " + self.key} if self.key else {})})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                p = json.load(r)["answers"]["answer"]["probabilities"]
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace").lower()
            if e.code in (400, 413, 422) and any(m in msg for m in REFUSAL_MARKERS):
                self.refused += 1
                eval_logger.warning(f"request refused by the server ({e.code}): {msg[:200]}")
                return [1.0 / len(opts)] * len(opts)
            raise
        return [float(p[str(i + 1)]) for i in range(len(opts))]

    def decide(self, items):
        if self.conc <= 1:
            return [self._one(it) for it in items]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.conc) as ex:
            return list(ex.map(self._one, items))


class _Engine:
    """A Decision Index engine raising `Unsupported` (any exception class of that name) for a declared limit is treated like a
    server refusal: equal probabilities (first option on the tie) and counted in `refused`."""

    def __init__(self, engine, **options):
        import importlib
        mod, _, cls = engine.partition(":")
        self.engine = getattr(importlib.import_module(mod), cls)(**options)
        self.refused = 0

    def decide(self, items):
        out = []
        for state, instr, opts in items:
            q = {"type": "choice", "instructions": instr, "criteria": {str(i + 1): o for i, o in enumerate(opts)}}
            try:
                resp, _ = self.engine(state, {"answer": q})
            except Exception as e:
                if type(e).__name__ != "Unsupported":
                    raise
                self.refused += 1
                eval_logger.warning(f"request refused by the engine: {str(e)[:200]}")
                out.append([1.0 / len(opts)] * len(opts))
                continue
            p = resp["answers"]["answer"]["probabilities"]
            out.append([float(p[str(i + 1)]) for i in range(len(opts))])
        return out


class _Pointer:
    EOT, DECIDE = "<|eot_id|>", "<think>"

    def __init__(self, pretrained, device="cuda", dtype="bfloat16", batch_tokens=32768, max_tokens=32768, revision=None, **_):
        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        path = pretrained if os.path.isdir(pretrained) else snapshot_download(pretrained, revision=revision)
        self.device, self.bt, self.maxt = device, int(batch_tokens), int(max_tokens)
        self.tok = AutoTokenizer.from_pretrained(path)
        lm = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype), attn_implementation="sdpa")
        self.body = lm.model.to(device).eval()
        del lm
        cfg = json.load(open(os.path.join(path, "pointer_config.json")))
        w = load_file(os.path.join(path, "pointer_head.safetensors"))
        self.q = torch.nn.Linear(cfg["hidden_size"], cfg["pointer_dim"]).to(device)
        self.k = torch.nn.Linear(cfg["hidden_size"], cfg["pointer_dim"]).to(device)
        self.q.load_state_dict({"weight": w["q.weight"], "bias": w["q.bias"]})
        self.k.load_state_dict({"weight": w["k.weight"], "bias": w["k.bias"]})
        self.scale = cfg["scale"]
        self.eot = self.tok.convert_tokens_to_ids(self.EOT)
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    @staticmethod
    def safe(t):
        return str(t).replace("<|", "<¦").replace("<think>", "<¦think>").replace("</think>", "<¦/think>")

    def encode(self, state, instr, opts):
        s = self.safe
        text = (f"본문:\n{s(state)}\n\n질문: {s(instr)}\n선택지:\n" + "".join(f"{s(f'{i + 1}: {o}')}{self.EOT}\n" for i, o in enumerate(opts))
                + self.DECIDE)
        return [self.tok.bos_token_id] + self.tok(text, add_special_tokens=False)["input_ids"]

    def decide(self, items):
        torch = self.torch
        seqs = [self.encode(*it) for it in items]
        for s in seqs:
            if len(s) > self.maxt:
                raise ValueError(f"request needs {len(s)} tokens > max_tokens {self.maxt} (refused, not truncated)")
        out = [None] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        j0 = 0
        with torch.inference_mode():
            while j0 < len(order):
                j = j0 + 1
                while j < len(order) and len(seqs[order[j]]) * (j - j0 + 1) <= self.bt:
                    j += 1
                grp = order[j0:j]
                L = max(len(seqs[g]) for g in grp)
                ids = torch.full((len(grp), L), self.pad, dtype=torch.long)
                am = torch.zeros_like(ids)
                for r, g in enumerate(grp):
                    ids[r, : len(seqs[g])] = torch.tensor(seqs[g])
                    am[r, : len(seqs[g])] = 1
                h = self.body(input_ids=ids.to(self.device), attention_mask=am.to(self.device)).last_hidden_state
                for r, g in enumerate(grp):
                    s = seqs[g]
                    pos = [t for t, x in enumerate(s) if x == self.eot]
                    assert len(pos) == len(items[g][2])
                    hh = h[r].float()
                    out[g] = torch.softmax((self.k(hh[pos]) @ self.q(hh[len(s) - 1])) * self.scale, -1).tolist()
                j0 = j
        return out


BACKENDS = {"systemone": _SystemOne, "engine": _Engine, "pointer": _Pointer}


@register_model("decision")
class DecisionLM(LM):
    def __init__(self, backend: str = "pointer", instruction: str = "auto", batch_size=16, **kwargs):
        super().__init__()
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {sorted(BACKENDS)}")
        kwargs.pop("device", None) if backend != "pointer" else None
        self.be = BACKENDS[backend](**kwargs)
        self.instruction = instruction
        self.bs = int(batch_size) if str(batch_size) != "auto" else 16
        self.stats = {"decisions": 0, "per_option_context": 0, "merged_duplicate_options": 0}

    @classmethod
    def create_from_arg_string(cls, arg_string, additional_config=None):
        from lm_eval.utils import simple_parse_args_string

        args = simple_parse_args_string(arg_string)
        extra = {k: v for k, v in (additional_config or {}).items() if v is not None and k in ("batch_size", "device")}
        return cls(**{**extra, **args})

    def _lang(self, text):
        return "ko" if HANGUL.search(text or "") else "en"

    def _instr(self, table, text):
        return table[self._lang(text)] if self.instruction == "auto" else self.instruction

    def loglikelihood(self, requests, disable_tqdm: bool = False) -> List[Tuple[float, bool]]:
        groups = OrderedDict()
        for i, r in enumerate(requests):
            key = (r.metadata[0], r.metadata[1]) if r.metadata else ("?", i)
            groups.setdefault(key, []).append(i)
        items, slots = [], []
        for idx in groups.values():
            ctxs = [requests[i].args[0] for i in idx]
            conts = [requests[i].args[1] for i in idx]
            if len(set(ctxs)) == 1:
                opts = [c.strip() for c in conts]
                state, instr = ctxs[0], self._instr(INSTR, ctxs[0] + "".join(conts))
            else:
                self.stats["per_option_context"] += 1
                pre = os.path.commonprefix(ctxs)
                if len(set(conts)) == 1 and all(len(c) > len(pre) for c in ctxs):
                    if pre and not pre[-1].isspace() and " " in pre:   # keep options whole words
                        pre = pre[: pre.rfind(" ") + 1]
                    opts = [c[len(pre):].strip() for c in ctxs]
                    state = pre + "_" + conts[0]
                    instr = self._instr(INSTR_BLANK, state)
                else:   # contexts that differ elsewhere: options are the completed sentences
                    opts = [(a + b).strip() for a, b in zip(ctxs, conts)]
                    lang = self._lang("".join(opts))
                    state, instr = STATE_SENT[lang], (INSTR_SENT[lang] if self.instruction == "auto" else self.instruction)
            uniq = list(OrderedDict.fromkeys(opts))
            if len(uniq) < len(opts):
                self.stats["merged_duplicate_options"] += 1
            items.append((state, instr, uniq))
            slots.append((idx, opts, uniq))
        self.stats["decisions"] += len(items)
        out = [None] * len(requests)
        for s in tqdm(range(0, len(items), self.bs), disable=disable_tqdm, desc="decisions"):
            probs = self.be.decide(items[s : s + self.bs])
            for (idx, opts, uniq), p in zip(slots[s : s + self.bs], probs):
                pm = dict(zip(uniq, p))
                best = max(pm, key=pm.get)
                for i, o in zip(idx, opts):
                    out[i] = (math.log(max(pm[o], 1e-30)), o == best)
        if hasattr(self.be, "refused"):
            self.stats["refused_by_server"] = self.be.refused
        eval_logger.info(f"decision adapter: {self.stats}")
        return out

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("decision models do not score free text (perplexity tasks are not applicable)")

    def generate_until(self, requests, disable_tqdm: bool = False):
        raise NotImplementedError("decision models do not generate (use the multiple-choice or *_decision variants)")
