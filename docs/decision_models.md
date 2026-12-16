# Evaluating decision models with lm-eval

This fork of [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (v0.4.13) adds
**decision models**: models that take a state and a typed question (`choice`) and return a probability for each option,
as in the System One / Decision Index request format, instead of token log-probabilities. Nothing in the original tasks
or the original model classes changes, so scores of ordinary language models are the same as upstream.

## What is added

| Component | Path | Purpose |
|---|---|---|
| `--model decision` | `lm_eval/models/decision.py` | Runs a decision model on multiple-choice tasks |
| `*_decision` task variants | `lm_eval/tasks/{kmmlu/decision, haerae, csatqa, kormedmcqa, global_mmlu/default/ko, belebele, commonsense_qa}` | Options given as their text instead of letters |
| `decision_ko`, `decision_en` | `lm_eval/tasks/decision/` | Korean and English task suites |
| `ece` metric | `lm_eval/api/metrics.py` | Expected calibration error of the top choice (15 equal-width bins) |
| `brier_score` | `lm_eval/api/metrics.py` | Now also handles tasks whose items have different numbers of options |

## How a document becomes one decision

lm-eval sends one loglikelihood request per answer option. The decision model class groups the requests of one document
(task, doc id) into a single decision and returns `log P(option)` for each option. `acc` is then the decision's argmax, and
`brier_score` and `ece` measure calibration. `acc_norm` divides by option length and is not meaningful for decision models.

The same rule applies to every task and every backend; nothing is tuned per benchmark:

- **Shared context** (most tasks): state = the rendered prompt; options = the continuations, keyed `1`..`n` in task order;
  instructions = `Which option is the correct answer?`
- **Per-option contexts** (Winogrande-style partial scoring): state = the sentence with the option position replaced by `_`;
  options = the texts that differ between the contexts; instructions = `Which option correctly fills the blank?`
- **Where the instructions come from**: both are the fixed instructions of the Decision Index 0.3 public suite
  (its MMLU-Pro and BBH rows, and its WinoGrande rows), used verbatim, so every decision model gets the prompt the public
  decision-model board already uses. For Korean text (the state contains Hangul) their Korean translations are used:
  `어느 선택지가 정답인가요?` and `어느 선택지가 빈칸을 올바르게 채우나요?`. `instruction=...` replaces both with one fixed string.
- **Order and items**: options keep the task's official order (no shuffling), and every item of the official split is scored
  (items whose options repeat are kept; repeated options are merged and share one probability, so ties go to the first option,
  as lm-eval does for language models).
- Duplicate option texts are merged and receive the same probability.
- Nothing is truncated. With the `pointer` backend a request longer than the declared limit raises an error. With the
  `systemone` and `engine` backends a request the server (or engine, via `Unsupported`) refuses for a declared capacity limit (HTTP 400/413/422 naming the limit) gets
  equal probabilities, so lm-eval takes the first option as for any tie, and the number of refused requests is logged
  (`refused_by_server`); report it next to the score.

## Why the `*_decision` variants exist

Several popular tasks list the options inside the prompt and score only the letter that follows `Answer:`
(KMMLU, HAE-RAE, Belebele, Global-MMLU, CommonsenseQA, CSAT-QA). A decision model then sees options that are just
`A`, `B`, `C`, `D` and has to map each letter back to text in the prompt, which is not how decision models are queried.
Each `*_decision` variant keeps the dataset, split, items, gold answers and prompt wording of the original task and changes
only one thing: the options are the option texts. This is the same cloze/continuation format lm-eval already uses for
ARC, HellaSwag, PIQA and `mmlu_continuation`, so ordinary language models can be scored on the variants too.

| Original task | Options in the original | Variant | Note |
|---|---|---|---|
| `kmmlu` | `A`–`D` | `kmmlu_decision` | same 45 subjects and groups |
| `haerae` | `(A)`–`(E)` | `haerae_decision` | prompt without the `### 선택지` block |
| `csatqa` | `(1)`–`(5)` | `csatqa_decision` | reads the Hub's parquet conversion (the Hub repo is a loading script, which current `datasets` refuses) |
| `kormedmcqa` | generative | `kormedmcqa_decision` | multiple choice over the five options |
| `global_mmlu_ko` | `A`–`D` | `global_mmlu_ko_decision` | Global-MMLU-Lite, Korean |
| `belebele_{kor_Hang,eng_Latn}` | `A`–`D` | `belebele_decision_{kor_Hang,eng_Latn}` | |
| `commonsense_qa` | `A`–`E` | `commonsense_qa_decision` | |
| `mmlu` | `A`–`D` | `mmlu_continuation` (upstream) | already in lm-eval |

The other tasks in the suites (KoBEST, ARC, HellaSwag, WinoGrande, PIQA, BoolQ, OpenBookQA, TruthfulQA-MC1, SIQA)
already give options as text and are used unchanged.

We recommend reporting both the original task and its `*_decision` variant for every model, so the effect of the
presentation is visible.

## Backends

```sh
# a decoder with a pointer head (KRong-Decide release layout: HF causal-LM checkpoint + pointer_config.json + pointer_head.safetensors)
lm_eval --model decision --model_args backend=pointer,pretrained=PATH_OR_HF_REPO --tasks decision_ko,decision_en --batch_size 64

# any server that speaks POST /v1/systemone {"model", "state", "questions"} (the Decision Index `http` wire format)
DECISION_API_KEY=... lm_eval --model decision --model_args backend=systemone,base_url=http://127.0.0.1:8000,model=my-decider --tasks decision_en

# a Decision Index engine class run in-process: engine(state, questions) -> (response, raw)
lm_eval --model decision --model_args backend=engine,engine=my_package.my_module:MyEngine,model=... --tasks decision_en
```

Ordinary language models run as usual, for example `--model hf --model_args pretrained=... --tasks decision_ko`.

## Checks

- On the original tasks this fork gives the same numbers as upstream v0.4.13 (Qwen3-1.7B, `arc_easy`, `kmmlu_accounting`,
  `haerae_general_knowledge` and `belebele_kor_Hang`, 100 items each).
- Generation and perplexity tasks raise `NotImplementedError` for decision models.

## License

MIT, as upstream. See `LICENSE.md`. All upstream code and tasks are by EleutherAI and the lm-evaluation-harness
contributors. Task datasets keep their own licenses.
