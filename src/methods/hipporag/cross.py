"""HippoRAG 2 on one model's index, read by another: a writer-reader cell.

--store is a finished HippoRAG run (results/hipporag/<writer>). The writer built its index: the
OpenIE fact graph, the synonym edges and the embedding stores. Here --model, the reader, runs
HippoRAG's retrieval on that index (query-to-fact matching, the recognition-memory filter, which is
an LLM call, and personalized PageRank) and answers from the top qa_top_k = 5 passages, with the
shared template and judge. So the only thing taken from the writer is the index.

The index is copied into this run and checked against the hashes it was built with; nothing is
built again. Runs in .venv-hipporag, like run.py. Dry run by default; --run calls the API, and the
same command resumes.

    .venv-hipporag/bin/python src/methods/hipporag/cross.py --store results/hipporag/mini \
      --model claude-opus-5-5 --reasoning-effort high --output results/hipporag/mini-opus --run
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")  # HippoRAG's progress bars
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.artifacts import digest, now, read, run_lock, save  # noqa: E402
from common.data import load  # noqa: E402
from common.eval import summarize  # noqa: E402
from common.llm import connection_settings, public_connections  # noqa: E402
from common.usage import PRICES, summarize_resources  # noqa: E402
from methods.hipporag.method import (COMMIT, MODELS, SETTINGS, VERSION, Transport, index_files, open_index,  # noqa: E402
                                     retrieve, sha)
from methods.hipporag.run import answer_question  # noqa: E402
from run import ledger  # noqa: E402

SOURCE = Path(__file__).resolve().parents[2]
ROOT = SOURCE.parent
DATA = ROOT / "data/locomo-conv26.json"
UNSERVED = {429, 503, 529}


def copy_index(store, sample_id, target):
    """The writer's HippoRAG save_dir, without its lock files or response caches."""
    source = store / "build" / sample_id / "hipporag"
    if target.exists():
        return
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("*.lock", "llm_cache"))


def read_with(hippo, model):
    """HippoRAG's query-time LLM calls (the filter) go to the reader. The index, opened under the
    writer's llm_name (its working directory is named after it), is not touched."""
    hippo.llm_model.request_model_name = model
    hippo.llm_model.llm_config.generate_params["model"] = model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=Path, required=True, help="finished HippoRAG run whose index is read")
    p.add_argument("--model", required=True, help="the reader: filter and answer")
    p.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high"], required=True,
                   help="the reader's effort, as in its own HippoRAG run")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8, help="questions answered concurrently")
    p.add_argument("--limit", type=int, help="smoke run: only the first N questions")
    p.add_argument("--run", action="store_true")
    args = p.parse_args()

    store, output = args.store.resolve(), args.output.resolve()
    source = read(store / "summary.json")
    if source.get("status") != "complete" or source.get("method") != "hipporag" or source["settings"]["unit"] != "turn":
        raise SystemExit(f"{store} is not a finished HippoRAG run with one passage per turn")
    if importlib.metadata.version("hipporag") != VERSION or source["settings"]["hipporag_commit"] != COMMIT:
        raise SystemExit("HippoRAG version differs from the store's")
    writer = source["settings"]["roles"]["work"]["model"]
    if writer == args.model:
        raise SystemExit("Reader and writer are the same model: that cell is the store's own run")
    pairs = load(DATA)
    sample = pairs[0][0]
    questions = [q for _, q in pairs][: args.limit]
    state = read(store / "build" / sample.id / "state.json")["result"]
    if state["files"] != source["index"]["files"]:
        raise SystemExit("Store's state and summary name different index files")
    reader_models = dict(MODELS, work=args.model, answer=args.model)
    config = dict(
        method="hipporag",
        operation="cross",
        hipporag_commit=COMMIT,
        hipporag_version=VERSION,
        data_sha256=sha(DATA),
        population="smoke" if args.limit else "full",
        question_ids=[q["id"] for q in questions],
        store=str(store.relative_to(ROOT)) if store.is_relative_to(ROOT) else str(store),
        store_manifest_sha256=hashlib.sha256((store / "manifest.json").read_bytes()).hexdigest(),
        store_index_sha256=digest(state["files"]),
        writer=dict(model=writer, reasoning_effort=source["settings"]["reasoning_effort"]),
        model=args.model,
        unit="turn",
        hipporag_config=source["settings"]["hipporag_config"],
        retrieval="the writer's index; the reader runs HippoRAG.retrieve (query-to-fact matching, recognition-memory "
                  "filter, PPR); context = top qa_top_k passages",
        patches=source["settings"]["patches"],
        answer_protocol="mem0_2025",
        judge_protocol="mem0_2025",
        reasoning_effort=args.reasoning_effort,
        prices=PRICES,
        roles=public_connections(connection_settings(models=reader_models)),
        answer_workers=args.workers,
        source_sha256={str(p.relative_to(SOURCE)): sha(p) for p in sorted(SOURCE.rglob("*.py"))},
        dependencies={d.metadata["Name"].lower(): d.version for d in sorted(
            importlib.metadata.distributions(), key=lambda d: d.metadata["Name"].lower())},
    )
    print(f"{writer}'s index ({store}), read by {args.model} ({args.reasoning_effort}) -> {output}", flush=True)
    if not args.run:
        print(json.dumps({k: v for k, v in config.items() if k not in ("question_ids", "source_sha256", "dependencies")}, indent=2))
        print("Dry run; no API calls or writes.")
        return

    with run_lock(output):
        manifest = output / "manifest.json"
        if manifest.exists():
            if read(manifest) != config:
                raise SystemExit("Configuration or code changed since this run started; choose a new output")
        else:
            save(manifest, config)
            shutil.copytree(SOURCE, output / "source/src", ignore=shutil.ignore_patterns("__pycache__"))
        save_dir = output / "index" / sample.id / "hipporag"
        copy_index(store, sample.id, save_dir)
        transport = Transport()
        # The index is opened as the writer configured it, then queried by the reader.
        MODELS.update(work=writer, answer=writer)
        transport.enter(output / "index" / sample.id)
        hippo = open_index(save_dir, transport)
        if index_files(hippo) != state["files"]:
            raise SystemExit("Copied index differs from the one the writer built")
        MODELS.update(work=args.model, answer=args.model)
        SETTINGS.update(reasoning_effort=args.reasoning_effort)
        read_with(hippo, args.model)
        index_sha = digest(state["files"])
        failures, futures = [], []
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for qa in questions:
                    directory = output / "questions" / qa["id"].replace(":", "_")
                    if (directory / "row.json").exists():
                        continue
                    try:
                        retrieval = retrieve(hippo, transport, qa, directory / "retrieval", index_sha)
                    except Exception as error:
                        traceback.print_exc()
                        failures.append(dict(id=qa["id"], type=type(error).__name__, error=str(error)))
                        continue
                    futures.append((qa, pool.submit(answer_question, qa, retrieval, directory)))
                for qa, future in futures:
                    try:
                        future.result()
                        print(f"answered {qa['id']}", flush=True)
                    except Exception as error:
                        traceback.print_exc()
                        failures.append(dict(id=qa["id"], type=type(error).__name__, error=str(error)))
        finally:
            hippo.close()
        if index_files(hippo) != state["files"]:
            raise SystemExit("The index changed while it was read")
        order = {q: i for i, q in enumerate(config["question_ids"])}
        rows = sorted((read(p) for p in (output / "questions").glob("*/row.json")), key=lambda r: order[r["id"]])
        physical = ledger(output)
        complete = [r["id"] for r in rows] == config["question_ids"] and not failures
        result = dict(
            method="hipporag",
            operation="cross",
            model=args.model,
            writer=writer,
            status="complete" if complete else "incomplete",
            settings=config,
            rows=rows,
            failures=failures,
            summary=summarize(rows) if rows else {},
            resources=summarize_resources(rows) if rows else {},
            index=state,
            dense_fallbacks=sum(r["dense_fallback"] for r in rows),
            # The build is the writer's: its cost and calls are the store's.
            build_calls=source["build_calls"],
            logical_construction_cost_usd=source["logical_construction_cost_usd"],
            unserved_query_attempts=sum(1 for c in physical["unresolved_or_failed_requests"] if c.get("http_status") in UNSERVED),
            updated_at=now(),
        )
        save(output / "summary.json", result)
        print(json.dumps(dict(status=result["status"], correct=sum(r["correct"] for r in rows), questions=len(rows),
                              query_usd=sum(r["query_cost_usd"] or 0 for r in rows),
                              dense_fallbacks=result["dense_fallbacks"])), flush=True)
        if not complete:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
