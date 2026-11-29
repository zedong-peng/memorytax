"""Answer a HippoRAG run's saved retrievals again with more of its ranked passages.

--store is a finished HippoRAG run (results/hipporag/<model>). Each question's retrieval saved its
top 20 passages in HippoRAG's order; this answers from the top --top-k of them instead of the
default 5, with the same model, template and judge. Nothing is retrieved again: the retrieval's
calls (filter and query embedding) are carried over from the store's row, so a question's cost is
the store's retrieval plus the new answer.

A sensitivity check: HippoRAG's qa_top_k of 5 was set for Wikipedia passages of about 100 words;
a LoCoMo turn has about 30, and 20 turns are about the context BM25 gives here.

Runs in the main environment. Dry run by default; --run calls the API, and the same command resumes.
"""

import argparse
import hashlib
import json
import signal
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import run as experiment  # noqa: E402
from common.answer import generate_answer  # noqa: E402
from common.artifacts import digest, now, read, run_lock, save  # noqa: E402
from common.data import load  # noqa: E402
from common.eval import judge, summarize, token_f1  # noqa: E402
from common.llm import DEFAULT_ENV, Client, connection_settings, context_metrics, public_connections, token_total  # noqa: E402
from common.usage import PRICES, billed_cost, standard_cost, summarize_resources  # noqa: E402

ROOT = experiment.ROOT
DATA = ROOT / "data/locomo-conv26.json"


def saved(store, qa):
    """The store's retrieval and row for one question, the retrieval checked against its digest."""
    directory = store / "questions" / qa["id"].replace(":", "_")
    record = read(directory / "retrieval/result.json")
    if digest(record["result"]) != record["result_sha256"] or record["identity"]["question"] != qa["question"]:
        raise ValueError(f"Saved retrieval does not match: {directory}")
    return record["result"], read(directory / "row.json")


def evaluate(qa, retrieval, stored, top_k, client, directory):
    docs = retrieval["value"]["top20"][:top_k]
    context = "\n".join(docs)
    answer = experiment.stage(
        directory / "answer",
        {"question": qa["question"], "context_sha256": digest(context), "template": "mem0_2025"},
        client,
        lambda: generate_answer(client, qa["question"], context),
    )
    prediction = answer["value"]
    judgment = experiment.stage(
        directory / "judge",
        {"prediction": prediction, "reference": qa["reference"], "question": qa["question"], "judge": "mem0_2025"},
        client,
        lambda: judge(client, qa["question"], qa["reference"], prediction, "mem0"),
    )
    # The retrieval happened in the store's run: its filter and embedding calls are carried over.
    searched = [{**c, "replayed": True, "reused_from_store": True} for c in stored["calls"]
                if c.get("role") in ("work", "embedding")]
    query = searched + answer["calls"]
    row = {
        **qa,
        "prediction": prediction,
        "correct": judgment["value"],
        "f1": token_f1(prediction, qa["reference"]),
        "calls": query + judgment["calls"],
        "generation_tokens": token_total(query, "generation"),
        "judge_tokens": token_total(judgment["calls"], "judge"),
        **context_metrics(context),
        "query_cost_usd": standard_cost(query),
        "query_billed_cost_usd": billed_cost(query),
        "query_latency_s": None,
        "composed_query_latency_s": stored["retrieval_latency_s"] + answer["active_seconds"],
        "latency_basis": "the store's retrieval plus this answer; not end-to-end",
        "dense_fallback": stored["dense_fallback"],
    }
    save(directory / "row.json", row)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", type=Path, required=True, help="finished HippoRAG run whose retrievals are reused")
    p.add_argument("--top-k", type=int, default=20, help="passages the answer sees (at most the 20 saved)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--env-file", type=Path, default=DEFAULT_ENV)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if not 1 <= args.top_k <= 20:
        raise SystemExit("--top-k must be between 1 and 20")

    store, output = args.store.resolve(), args.output.resolve()
    source = read(store / "summary.json")
    if source.get("status") != "complete" or source.get("method") != "hipporag":
        raise SystemExit(f"{store} is not a finished HippoRAG run")
    questions = [qa for _, qa in load(DATA.read_bytes())]
    models = {role: source["settings"]["roles"][role]["model"] for role in ("work", "answer", "judge", "embedding")}
    effort = source["settings"]["reasoning_effort"]
    config = {
        "method": "hipporag",
        "operation": "reanswer",
        "store": str(store.relative_to(ROOT)) if store.is_relative_to(ROOT) else str(store),
        "store_manifest_sha256": hashlib.sha256((store / "manifest.json").read_bytes()).hexdigest(),
        "top_k": args.top_k,
        "model": models["answer"],
        "answer_protocol": "mem0_2025",
        "judge_protocol": "mem0_2025",
        "question_ids": [q["id"] for q in questions],
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "code_sha256": experiment.code_digest(),
        "roles": public_connections(connection_settings(args.env_file, models=models)),
        "reasoning_effort": effort,
        "prices": PRICES,
    }
    print(f"top {args.top_k} of {store}'s retrievals, answered by {models['answer']} ({effort}) -> {output}", flush=True)
    if not args.run:
        print(json.dumps({k: v for k, v in config.items() if k != "question_ids"}, indent=2))
        print("Dry run; no API calls or writes.")
        return

    signal.signal(signal.SIGINT, lambda *_: experiment.STOP.set())
    signal.signal(signal.SIGTERM, lambda *_: experiment.STOP.set())
    with run_lock(output):
        manifest = output / "manifest.json"
        if manifest.exists() and read(manifest) != config:
            raise SystemExit("Configuration or code changed since this run started; choose a new output")
        save(manifest, config)
        client = Client(args.env_file, models=models, reasoning_effort=effort)
        rows, failures = [], []
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {}
                for qa in questions:
                    retrieval, stored = saved(store, qa)
                    futures[pool.submit(evaluate, qa, retrieval, stored, args.top_k, client,
                                        output / "questions" / qa["id"].replace(":", "_"))] = qa["id"]
                for future in as_completed(futures):
                    try:
                        rows.append(future.result())
                    except Exception as error:
                        failures.append({"id": futures[future], "error_type": type(error).__name__, "message": str(error)})
        finally:
            client.close()
        order = {q["id"]: i for i, q in enumerate(questions)}
        rows.sort(key=lambda r: order[r["id"]])
        result = {
            "dataset": "locomo",
            "method": "hipporag",
            "model": models["answer"],
            "settings": config,
            "rows": rows,
            "failures": failures,
            "status": "complete" if len(rows) == len(questions) else "incomplete",
            "summary": summarize(rows) if rows else {},
            "resources": summarize_resources(rows) if rows else {},
            # The build is the store's.
            "build_calls": source["build_calls"],
            "logical_construction_cost_usd": source["logical_construction_cost_usd"],
            "ledger": experiment.ledger(output),
            "updated_at": now(),
        }
        save(output / "summary.json", result)
        print(f"{len(rows)}/{len(questions)} answered, {sum(r['correct'] for r in rows)} correct; "
              f"{len(failures)} failed", flush=True)
        if failures:
            raise SystemExit("Unfinished questions; run the same command again to resume")


if __name__ == "__main__":
    main()
