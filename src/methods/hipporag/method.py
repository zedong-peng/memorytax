"""HippoRAG 2 (OSU-NLP-Group/HippoRAG 2.0.0a5) with every model call through the metered client.

HippoRAG builds its own requests (prompts, token limits, temperature) and holds two OpenAI SDK
clients, one for chat and one for embeddings. Here both are replaced by a stand-in that sends the
same request through common.llm.Client, which saves it and replays it on resume. HippoRAG's code,
prompts and settings are otherwise used as installed.
"""

import hashlib
import json
import os
import re
import shutil
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from common.artifacts import checkpoint, digest, verified
from common.llm import Client

VERSION = "2.0.0a5"
COMMIT = "d5c8329422e0a0b834a15874545cb6a74b4f9b26"
MODELS = dict(
    work="gpt-4o-mini",
    answer="gpt-4o-mini",
    judge="gpt-4o-mini",
    embedding="text-embedding-3-small",
)
# run.py sets the build/answer model and its reasoning effort before anything is called.
SETTINGS = dict(reasoning_effort="none")
# The only BaseConfig fields set here; every other field keeps HippoRAG's default (README.md).
OVERRIDES = dict(
    # NV-Embed-v2 (the default) needs a GPU; text-embedding-3-small is the README's quick-start
    # embedder and the one Mem0 and Zep use in this study.
    embedding_model_name="text-embedding-3-small",
    embedding_provider="openai",
    # Requests leave only through the stand-in; these URLs are never contacted.
    llm_base_url="http://127.0.0.1:9/v1",
    embedding_base_url="http://127.0.0.1:9/v1",
    # What HippoRAG sends to OpenAI's own endpoint (max_completion_tokens, not max_tokens).
    llm_supports_max_completion_tokens=True,
)
UNITS = ("turn", "session")
# The recognition-memory filter answers in DSPy's field format, "[[ ## fact_after_filter ## ]]". Upstream
# matches the markers with single spaces only; GPT-6 Luna sometimes writes "[[ ## completed ##]]", and
# the unparsed answer then counts as an empty filter (dense retrieval only). The markers are rewritten
# to the exact form before upstream's parser runs; nothing else in the answer changes.
MARKER = re.compile(r"\[\[\s*##\s*(\w+)\s*##\s*\]\]")


def patch_filter():
    from hipporag.rerank import DSPyFilter

    upstream = DSPyFilter.parse_filter
    if getattr(upstream, "memory_tax", False):
        return

    def parse_filter(self, response):
        return upstream(self, MARKER.sub(lambda m: f"[[ ## {m.group(1)} ## ]]", response))

    parse_filter.memory_tax = True
    DSPyFilter.parse_filter = parse_filter


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def line(turn):
    """A turn as full context shows it (common.answer.document): date, speaker, text."""
    return f"{turn.date} | {turn.speaker}: {turn.text}"


def passages(sample, unit, turn_limit=None):
    """The documents HippoRAG indexes: one per turn, or one per session (its turns' lines)."""
    turns = sample.turns[:turn_limit]
    if unit == "turn":
        docs = [line(t) for t in turns]
    elif unit == "session":
        groups = {}
        for t in turns:
            groups.setdefault(t.session, []).append(line(t))
        docs = ["\n".join(lines) for lines in groups.values()]
    else:
        raise ValueError(f"Unknown passage unit {unit}")
    if len(set(docs)) != len(docs):
        raise ValueError("HippoRAG merges identical passages; these must be distinct")
    return docs


class Transport:
    """Stands in for HippoRAG's OpenAI SDK clients. Each request is saved under the current scope,
    keyed by its content and occurrence, so a resumed build or question replays instead of paying."""

    def __init__(self):
        self.lock = threading.Lock()
        self.scope, self.counts, self.errors = None, {}, []

    def enter(self, scope, hippo=None):
        """Record the next requests under scope. HippoRAG's response cache is kept per scope too, so
        no question is answered from another's cached request."""
        with self.lock:
            self.scope, self.counts, self.errors = Path(scope), {}, []
        if hippo is not None:
            use_cache(hippo, scope)
            hippo.query_to_embedding = {"triple": {}, "passage": {}}

    def request(self, endpoint, role, payload):
        api = Client(models=MODELS, reasoning_effort=SETTINGS["reasoning_effort"], timeout=180)
        try:
            if role == "work":
                # Same model settings as every other method: the run's effort; no temperature for
                # GPT-6 Luna or Claude Opus 5.5, and an output floor that leaves room for reasoning.
                payload = api.generation_payload(payload, role)
            key = digest({"endpoint": endpoint, "role": role, "payload": payload})
            with self.lock:
                scope = self.scope
                occurrence = self.counts.get(key, 0)
                self.counts[key] = occurrence + 1
            if scope is None:
                raise RuntimeError("HippoRAG made a model call outside a recorded scope")
            directory = scope / "api" / f"{key}-{occurrence}"
            for attempt in range(ATTEMPTS):
                api.reset(directory)
                body = api.post(endpoint, payload, role=role)
                if role == "embedding":
                    return check_embeddings(body, payload)
                api.validate_generation_response(body, payload["model"])
                problem = invalid(payload, body)
                if problem is None or attempt == ATTEMPTS - 1:
                    # After the last attempt upstream sees the answer as it is, and fails as it would.
                    return body
                # An invalid answer would replay forever; it is set aside, its cost still in the
                # ledger, and the request sent again, as run.py does for invalid model output.
                aside = directory.with_name(f"{directory.name}.invalid-{attempt + 1}")
                os.replace(directory, aside)
            return body
        except Exception as error:
            with self.lock:
                self.errors.append(f"{type(error).__name__}: {error}")
            raise
        finally:
            api.close()

    def sdk(self):
        from openai.types import CreateEmbeddingResponse
        from openai.types.chat import ChatCompletion

        def chat(**params):
            return ChatCompletion.model_validate(self.request("/chat/completions", "work", params))

        def embed(**params):
            return CreateEmbeddingResponse.model_validate(self.request("/embeddings", "embedding", params))

        close = lambda: None
        return (SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=chat)), close=close),
                SimpleNamespace(embeddings=SimpleNamespace(create=embed), close=close))


ATTEMPTS = 3


def invalid(payload, body):
    """Why the answer is unusable, or None: empty, or an OpenIE answer upstream's own parser rejects
    (a reasoning model may name the field "triple_list", as the prompt's wording does)."""
    from hipporag.information_extraction.openie_openai import _extract_json_list_field, _extract_ner_from_response
    from hipporag.prompts.templates.ner import ner_system
    from hipporag.prompts.templates.triple_extraction import ner_conditioned_re_system
    from hipporag.utils.llm_utils import fix_broken_generated_json

    choice = body["choices"][0]
    text = choice["message"].get("content")
    if not isinstance(text, str) or not text.strip():
        return "empty answer"
    if choice.get("finish_reason") == "length":
        text = fix_broken_generated_json(text)  # as upstream does before parsing
    system = payload["messages"][0]["content"] if payload["messages"][0]["role"] == "system" else None
    try:
        if system == ner_system:
            _extract_ner_from_response(text)
        elif system == ner_conditioned_re_system:
            _extract_json_list_field(text, "triples")
    except ValueError as error:
        return str(error)
    return None


def use_cache(hippo, scope):
    """HippoRAG's sqlite response cache, one per scope (it leaves a lock file per key prefix)."""
    cache = Path(scope) / "llm_cache"
    cache.mkdir(parents=True, exist_ok=True)
    hippo.llm_model.cache_file_name = str(cache / "cache.sqlite")


def check_embeddings(body, payload):
    inputs = payload["input"]
    n = len(inputs) if isinstance(inputs, list) else 1
    vectors = sorted(body["data"], key=lambda x: x["index"])
    if [x["index"] for x in vectors] != list(range(n)):
        raise ValueError("Embedding indices/count differ")
    if any(len(x["embedding"]) != 1536 for x in vectors):
        raise ValueError("Expected 1536-dimensional embeddings")
    return body


def config():
    from hipporag.utils.config_utils import BaseConfig

    return BaseConfig(llm_name=MODELS["work"], **OVERRIDES)


def public_config(cfg):
    """Every BaseConfig field as the run used it, without the per-run directory."""
    return {k: v for k, v in asdict(cfg).items() if k != "save_dir"}


def open_index(save_dir, transport):
    from hipporag import HippoRAG

    # HippoRAG's SDK clients need a key to be constructed; they are replaced before any request.
    os.environ.setdefault("OPENAI_API_KEY", "unused-requests-go-through-common-llm")
    patch_filter()
    cfg = config()
    cfg.save_dir = str(save_dir)
    hippo = HippoRAG(global_config=cfg)
    chat, embeddings = transport.sdk()
    hippo.llm_model.openai_client.close()
    hippo.embedding_model.client.close()
    hippo.llm_model.openai_client = chat
    hippo.embedding_model.client = embeddings
    if hippo.extraction_llm is not hippo.llm_model or hippo.qa_llm is not hippo.llm_model:
        raise RuntimeError("Expected one HippoRAG LLM for extraction, filtering and QA")
    return hippo


def index_files(hippo):
    """Hashes of the built index: graph, OpenIE state, embedding stores, manifest."""
    root = Path(hippo.working_dir)
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and not p.name.endswith(".lock")}


def build(sample, directory, transport, unit, turn_limit=None):
    """Index the conversation once; a finished index is reopened, an unfinished one rebuilt from the
    saved API responses."""
    docs = passages(sample, unit, turn_limit)
    identity = dict(conversation=sample.id, unit=unit, passages=docs, hipporag=COMMIT,
                    config=public_config(config()), reasoning_effort=SETTINGS["reasoning_effort"])
    state_path = directory / "state.json"
    state = verified(state_path, identity)
    save_dir = directory / "hipporag"
    if state is None:
        # An unfinished build starts over from the saved API responses alone; HippoRAG's own
        # caches may hold answers the stand-in has since set aside.
        for stale in (save_dir, directory / "llm_cache"):
            if stale.exists():
                shutil.rmtree(stale)
    transport.enter(directory)
    hippo = open_index(save_dir, transport)
    use_cache(hippo, directory)
    if state is not None:
        if index_files(hippo) != state["files"]:
            raise ValueError("HippoRAG index differs from the one built")
        return hippo, state
    began = time.perf_counter()
    hippo.index(docs)
    if transport.errors:
        raise RuntimeError(f"Build requests failed: {transport.errors[:3]}")
    info = hippo.get_graph_info()
    state = dict(files=index_files(hippo), graph={k: int(v) if isinstance(v, (int, float)) else v for k, v in info.items()},
                 passages=len(docs), seconds=time.perf_counter() - began)
    checkpoint(state_path, identity, state)
    print(f"build {sample.id}: {len(docs)} passages, {json.dumps(state['graph'])}", flush=True)
    return hippo, state


def retrieve(hippo, transport, qa, directory, index_sha):
    """HippoRAG 2's retrieval for one question: query-to-fact matching, the recognition-memory filter
    (one LLM call), then personalized PageRank. The context is the top qa_top_k passages."""
    k = hippo.global_config.qa_top_k
    identity = dict(question=qa["question"], index_sha256=index_sha, qa_top_k=k, hipporag=COMMIT)
    path = directory / "result.json"
    previous = verified(path, identity)
    if previous is not None:
        return previous
    transport.enter(directory, hippo)
    began = time.perf_counter()
    [solution] = hippo.retrieve([qa["question"]])
    if transport.errors:
        # HippoRAG's filter treats a failed request like an empty filter; here it fails the question.
        raise RuntimeError(f"Retrieval requests failed: {transport.errors[:3]}")
    docs = list(solution.docs[:k])
    value = dict(
        context="\n".join(docs),
        docs=docs,
        top20=list(solution.docs[:20]),
        top20_scores=[float(s) for s in solution.doc_scores[:20]],
        facts_after_filter=[list(f) for f in solution.graph_seeds or []],
        # No fact survives the filter: HippoRAG falls back to dense passage retrieval.
        dense_fallback=not solution.graph_seeds,
    )
    result = dict(value=value, calls=[], active_seconds=time.perf_counter() - began, resumed=False)
    checkpoint(path, identity, result)
    return result
