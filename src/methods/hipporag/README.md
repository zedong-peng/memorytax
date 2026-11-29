# HippoRAG 2: OSU-NLP-Group/HippoRAG 2.0.0a5

[HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) (Gutiérrez et al., ICML 2025), installed from commit `d5c8329` (6 October 2026, version 2.0.0a5) into its own `.venv-hipporag` from `requirements.txt`: it pins the openai SDK 3.x (the main environment has 2.30) and torch. No local model is loaded, so torch is the CPU wheel.

HippoRAG's own `index()` builds the store and its own `retrieve()` picks the passages; the answer and the verdict are the shared ones (Mem0's 2025 template, GPT-4o-mini judge), as for full context, BM25, Mem0 and Zep.

## Settings

Every `BaseConfig` field keeps HippoRAG's default except the ones below. The manifest of each run records the whole `BaseConfig` as it was used.

| Setting | Here | HippoRAG default | Why |
| --- | --- | --- | --- |
| Passage | one per turn, `{date} \| {speaker}: {text}` | whatever documents are passed, one chunk each | The turn is the unit LoCoMo marks evidence by, and the one BM25 ranks and Mem0 writes here. It is also nearest the passages HippoRAG 2 was built and tuned on: conv-26's turn lines have a median of 30 words, the passages of HippoRAG's MuSiQue, 2Wiki and HotpotQA corpora (`reproduce/dataset`) 72, 47 and 83; a session has 670. Only the turn text goes in, as for the other memory methods, not the photo captions. |
| Embedding | `text-embedding-3-small` | `nvidia/NV-Embed-v2` | NV-Embed-v2 is a 7B model and needs a GPU, which this machine lacks. `text-embedding-3-small` is the embedder of HippoRAG's README quick start and the one Mem0 and Zep use here. OpenAI embeddings take no query instruction, so HippoRAG embeds each question once, for facts and passages alike. |
| LLM | the cell's model, for OpenIE, the filter and the answer | `gpt-4o-mini` | As for Mem0 and Zep, one model builds the store and answers. HippoRAG uses one LLM for extraction and filtering. |
| Reasoning | GPT-6 Luna and Claude Opus 5.5 at effort high | none | The effort of every other cell. For those two models the temperature is dropped (they take none) and every output limit is raised to 16,000 tokens so reasoning fits (`common/llm.py`); GPT-4o-mini keeps HippoRAG's temperature 0 and limits. |
| Answer | Mem0's 2025 template over the top `qa_top_k` = 5 passages | HippoRAG's QA prompt, a MuSiQue one-shot that labels each passage "Wikipedia Title" | Every memory method answers with the same template, so only the memory differs. |
| Output-limit field | `max_completion_tokens` | `max_completion_tokens` for OpenAI's own endpoint | Requests leave through the stand-in below, so HippoRAG is told what it would send to OpenAI. |

Defaults kept, among others: online OpenIE, named entities then triples, with output limits of 2,048 and 4,096 tokens and temperature 0; synonym edges between entities above cosine 0.8 (top 2,047); the DSPy recognition-memory filter with its built-in prompt, over the top 5 facts (`linking_top_k`); personalized PageRank with damping 0.5 and passage weight 0.05; `retrieval_top_k` 200; an undirected graph; the Parquet vector store; embedding batches of 16.

## Patches

In `method.py`; the installed source is untouched.

- **Model calls.** HippoRAG's two OpenAI SDK clients are replaced by a stand-in that sends the same request through `common.llm.Client`, which saves it before it is parsed, replays it on resume, and speaks the Responses API to GPT-6 Luna and the Messages API to Claude Opus 5.5. A request that fails during retrieval fails the question; upstream would treat it as an empty filter and fall back to dense retrieval.
- **Filter markers.** The filter answers in DSPy's field format, `[[ ## fact_after_filter ## ]]`, and upstream matches the markers with single spaces only. GPT-6 Luna sometimes writes `[[ ## completed ##]]`; upstream then reads the whole answer as unparseable and keeps no fact, falling back to dense retrieval (two of three questions in a smoke run). The markers are rewritten to the exact form before upstream's parser runs.
- **Caches.** HippoRAG's sqlite response cache is kept per build and per question, and each question is embedded afresh, so no question reuses another's requests.

## Writer and reader

`cross.py` runs a writer–reader cell: the index one model built (`results/hipporag/<writer>`), read by another. The index (OpenIE graph, synonym edges, embedding stores) is copied into the run and checked against the hashes it was built with; nothing is built again. The reader runs HippoRAG's retrieval on it, the recognition-memory filter included, and answers from the top five passages, so the only thing taken from the writer is the index. A question's cost is the reader's retrieval and answer; the build is the writer's.

```sh
.venv-hipporag/bin/python src/methods/hipporag/cross.py --store results/hipporag/mini --model claude-opus-5-5 \
  --reasoning-effort high --output results/hipporag/mini-opus --run
```

or `src/reproduce.py hipporag mini-opus --run`. Outputs are `results/hipporag/<writer>-<reader>/`, as for Mem0 and Zep.

## Variants not reported

The paper reports HippoRAG with its default retrieval only. Two variants were run and are kept, code and outputs, but are not in the paper: `hipporag-session` (`run.py --unit session`, one passage per session; GPT-4o-mini and GPT-6 Luna) and `hipporag-top20` (`reanswer.py`, the default run's retrievals answered from their top 20 passages; GPT-4o-mini and GPT-6 Luna). Their outputs are in `results/hipporag-session/` and `results/hipporag-top20/`.

## Running

```sh
.venv-hipporag/bin/python src/methods/hipporag/run.py --model claude-opus-5-5 --reasoning-effort high \
  --output results/hipporag/opus --run
```

or `src/reproduce.py hipporag opus --run`. Questions are retrieved one at a time (HippoRAG keeps per-query state on the index) and answered eight at a time. An unfinished build is rebuilt from its saved responses; a finished one is reopened and checked against the file hashes it was built with.

Cost is the list price of the successful calls, build and query (`common/usage.py`), as run.py's ledger counts it for the other memory methods. Requests turned away with HTTP 429, 503 or 529 were not served; any other failed or interrupted request is listed in `summary.json` (`uncertain_construction_attempts`, and per question `unresolved_or_failed_requests`).

## The runs in the paper (29–30 November 2026)

The paper reports `hipporag/<model>` for the three models (Table 1) and the six `hipporag/<writer>-<reader>` cells (Table 2).

- **Endpoints.** The endpoints in `.env` had changed since the other cells ran. The OpenCode Go key for GPT-6 Luna had expired, so GPT-6 Luna went through OpenLux (`OPENLUX_LUNA_*`), which counts input tokens as OpenAI does. OpenLux's GPT-4o-mini group answered every request with 429 ("upstream load is saturated") from about 23:58 on 29 November for over an hour, so the rest of the GPT-4o-mini calls (the filter, the answer and the judge) went through OpenRouter, which served them from OpenAI. Embeddings stayed on OpenLux. Each saved request names its endpoint. The model in every call is the one named; costs are list prices whatever the endpoint.
  - `hipporag/mini`: the build, 106 retrievals and 101 answers and verdicts through OpenLux; the other 46 retrievals and 51 answers and verdicts through OpenRouter.
  - `hipporag/luna-high`: the build and every retrieval through OpenLux; answers and verdicts through OpenRouter (GPT-4o-mini judge) and OpenLux (GPT-6 Luna).
  - `hipporag-session/*`: GPT-4o-mini through OpenRouter throughout. `hipporag-top20/*` reuse the main cells' builds and retrievals; their answers and verdicts went through OpenRouter (GPT-4o-mini) and OpenLux (GPT-6 Luna).
  
  Each move kept the original manifest and source as `manifest.openlux.json` and `source.openlux/`. Stages that could not be resumed under another endpoint (a saved request names its endpoint) were moved to `set-aside/` unfinished, with their requests; their cost is in the run's ledger but in no question's cost.
- **Claude Opus 5.5** (30 November 2026). On 29 November the Anthropic key in `.env` was refused by api.anthropic.com (401); OpenLux, which also serves Claude Opus 5.5, adds a system prompt of its own to every request (about 300 input tokens), so it was not used. `.env` gained a working key on 30 November (`ANTHROPIC_*`, which `CLAUDE_OPUS_5_5_*` point to), and every HippoRAG Claude Opus 5.5 call, in `hipporag/opus` and in the writer–reader cells, went to api.anthropic.com through the Messages API, at effort high. In those runs GPT-4o-mini (the judge, and a reader) went through OpenRouter and GPT-6 Luna and the embeddings through OpenLux, as above. `hipporag/opus` cost $7.23 to build (838 OpenIE calls; 2,413 triples) and $3.80 for its 152 questions, at list prices.
- **Writer and reader** (30 November 2026). The six cells from `cross.py`, each reading a finished `hipporag/<writer>` index, ran with the endpoints above; no request failed or was turned away. The four cells read by GPT-4o-mini or GPT-6 Luna cost $0.06–0.08 each for their questions, and the two read by Claude Opus 5.5 $3.84 each, at list prices.
- **Code.** `hipporag/mini` was started before the OpenIE retry was added (`manifest.openlux.json`); none of its 838 OpenIE answers fails upstream's parser, so the retry would not have changed it. The GPT-6 Luna build set one triple answer aside (it named the field `triple_list`) and asked again.
- **The filter's markers.** GPT-6 Luna's filter answers miss upstream's exact markers in 80 of 152 questions on its own graph, and in 73 and 67 on GPT-4o-mini's and Claude Opus 5.5's; without the patch these would have fallen back to dense retrieval. GPT-4o-mini's and Claude Opus 5.5's never do.
