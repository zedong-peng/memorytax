"""HippoRAG 2 on LoCoMo conv-26: index the conversation, then retrieve, answer and judge each question.

Runs in its own environment (.venv-hipporag, requirements.txt here). Running the same command again
resumes from the saved index and the per-question stages; saved API responses are replayed, not paid
for again.
"""

import argparse
import importlib.metadata
import os
import json
import shutil
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")  # HippoRAG's progress bars
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.answer import generate_answer
from common.artifacts import digest, read, run_lock, save
from common.data import load
from common.eval import judge, summarize, token_f1
from common.llm import Client, connection_settings, context_metrics, public_connections, token_total
from common.usage import PRICES, billed_cost, standard_cost, summarize_resources
from methods.hipporag.method import (COMMIT, MODELS, OVERRIDES, SETTINGS, UNITS, VERSION, Transport, build,
                                     config, passages, public_config, retrieve, sha)
from run import ledger, stage

SOURCE = Path(__file__).resolve().parents[2]
DATA = SOURCE.parent / "data/locomo-conv26.json"
# HTTP 429/503/529 mean the request was not served, so it was not billed.
UNSERVED = {429, 503, 529}


def answer_question(qa, retrieval, directory):
    context = retrieval["value"]["context"]
    client = Client(models=MODELS, reasoning_effort=SETTINGS["reasoning_effort"], timeout=180)
    try:
        answer = stage(
            directory / "answer",
            dict(question=qa["question"], context_sha256=digest(context), template="mem0_2025"),
            client,
            lambda: generate_answer(client, qa["question"], context),
        )
        judgment = stage(
            directory / "judge",
            dict(question=qa["question"], reference=qa["reference"], prediction=answer["value"], judge="mem0_2025"),
            client,
            lambda: judge(client, qa["question"], qa["reference"], answer["value"], "mem0"),
        )
        physical = ledger(directory)
        calls = [c for c in physical["calls"] if c["role"] != "judge"]
        # Failed or interrupted requests are listed, not priced: cost is the list price of the
        # successful calls, as run.py's ledger counts it for the other memory methods.
        unknown = [c for c in physical["unresolved_or_failed_requests"]
                   if c["role"] != "judge" and c.get("http_status") not in UNSERVED]
        row = {
            **qa,
            "prediction": answer["value"],
            "correct": judgment["value"],
            "f1": token_f1(answer["value"], qa["reference"]),
            "calls": calls + judgment["calls"],
            "generation_tokens": token_total(calls, "generation"),
            "judge_tokens": token_total(judgment["calls"], "judge"),
            **context_metrics(context),
            "query_cost_usd": standard_cost(calls),
            "unresolved_or_failed_requests": unknown,
            "query_billed_cost_usd": billed_cost(calls),
            "query_latency_s": None,
            "retrieval_latency_s": retrieval["active_seconds"],
            "answer_latency_s": answer["active_seconds"],
            "composed_query_latency_s": retrieval["active_seconds"] + answer["active_seconds"],
            "latency_basis": "separately checkpointed retrieval and answer; not end-to-end",
            "dense_fallback": retrieval["value"]["dense_fallback"],
            "facts_after_filter": len(retrieval["value"]["facts_after_filter"]),
        }
        save(directory / "row.json", row)
        return row
    finally:
        client.close()


def collect(output, config, failures, state):
    order = {q: i for i, q in enumerate(config["question_ids"])}
    rows = sorted((read(p) for p in (output / "questions").glob("*/row.json")), key=lambda r: order[r["id"]])
    physical = ledger(output)
    build_calls = [c for c in physical["calls"] if c["phase"] == "construction"]
    failed = [c for c in physical["unresolved_or_failed_requests"] if c["path"].startswith("build/")]
    # Requests turned away with 429/503/529 were not served; any other failure may have been billed,
    # and is listed. The cost is the list price of the successful calls.
    uncertain = [c for c in failed if c.get("http_status") not in UNSERVED]
    cost = standard_cost(build_calls)
    complete = [r["id"] for r in rows] == config["question_ids"] and not failures
    doc = dict(
        method="hipporag",
        model=config["roles"]["answer"]["model"],
        status="complete" if complete else "incomplete",
        settings=config,
        rows=rows,
        failures=failures,
        summary=summarize(rows) if rows else {},
        resources=summarize_resources(rows) if rows else {},
        index=state,
        dense_fallbacks=sum(r["dense_fallback"] for r in rows),
        construction=[dict(cost_usd=cost)],
        logical_construction_cost_usd=cost,
        unserved_construction_attempts=len(failed) - len(uncertain),
        uncertain_construction_attempts=uncertain,
        build_calls=build_calls,
    )
    save(output / "summary.json", doc)
    return doc


def execute(args, config, sample, questions):
    output = args.output
    transport = Transport()
    failures, futures, state = [], [], None
    try:
        hippo, state = build(sample, output / "build" / sample.id, transport, args.unit, args.turn_limit)
        index_sha = digest(state["files"])
        # HippoRAG's retrieval keeps per-query state on the index object, so questions are retrieved
        # one at a time; answers and verdicts overlap.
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
        hippo.close()
    except Exception as error:
        traceback.print_exc()
        failures.append(dict(conversation=sample.id, type=type(error).__name__, error=str(error)))
    return collect(output, config, failures, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, help="indexing, filtering and answering; judge and embedding stay fixed")
    parser.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high"], default="none")
    parser.add_argument("--unit", choices=UNITS, default="turn", help="what one HippoRAG passage is")
    parser.add_argument("--workers", type=int, default=8, help="questions answered concurrently")
    parser.add_argument("--limit", type=int, help="smoke run: only the first N questions")
    parser.add_argument("--turn-limit", type=int, help="smoke run: only the first N turns of the history")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.turn_limit and not args.limit:
        raise ValueError("Partial history is only allowed in a smoke run")
    MODELS.update(work=args.model, answer=args.model)
    SETTINGS.update(reasoning_effort=args.reasoning_effort)
    args.output = args.output.resolve()
    if importlib.metadata.version("hipporag") != VERSION:
        raise ValueError("HippoRAG version mismatch")
    pairs = load(DATA)
    sample = pairs[0][0]
    questions = [q for _, q in pairs][: args.limit]
    docs = passages(sample, args.unit, args.turn_limit)
    config_ = dict(
        hipporag_commit=COMMIT,
        hipporag_version=VERSION,
        data_sha256=sha(DATA),
        population="smoke" if args.limit else "full",
        question_ids=[q["id"] for q in questions],
        unit=args.unit,
        turn_limit=args.turn_limit,
        passages=len(docs),
        passage_format="'{date} | {speaker}: {text}', one line per turn; turn text only, as for the other memory methods",
        hipporag_config=public_config(config()),
        hipporag_overrides={k: v for k, v in OVERRIDES.items() if not k.endswith("_base_url")},
        retrieval="HippoRAG.retrieve: query-to-fact matching, recognition-memory filter, PPR; context = top qa_top_k passages",
        patches=["filter answer markers rewritten to DSPy's exact '[[ ## name ## ]]' before upstream parse_filter",
                 "model calls through common.llm.Client in place of HippoRAG's OpenAI SDK clients",
                 "HippoRAG's sqlite response cache kept per build and per question"],
        answer_protocol="mem0_2025",
        judge_protocol="mem0_2025",
        reasoning_effort=args.reasoning_effort,
        prices=PRICES,
        roles=public_connections(connection_settings(models=MODELS)),
        answer_workers=args.workers,
        source_sha256={str(p.relative_to(SOURCE)): sha(p) for p in sorted(SOURCE.rglob("*.py"))},
        dependencies={d.metadata["Name"].lower(): d.version for d in sorted(
            importlib.metadata.distributions(), key=lambda d: d.metadata["Name"].lower())},
    )
    with run_lock(args.output):
        manifest = args.output / "manifest.json"
        if manifest.exists():
            if read(manifest) != config_:
                raise ValueError("Frozen run configuration/source differs; use the saved source or a new output")
        elif args.run:
            save(manifest, config_)
            shutil.copytree(SOURCE, args.output / "source/src", ignore=shutil.ignore_patterns("__pycache__"))
        print(json.dumps(dict(population=config_["population"], questions=len(questions), unit=args.unit,
                              passages=len(docs))), flush=True)
        if args.run:
            result = execute(args, config_, sample, questions)
            print(json.dumps(dict(status=result["status"], correct=sum(r["correct"] for r in result["rows"]),
                                  questions=len(result["rows"]), build_usd=result["logical_construction_cost_usd"],
                                  query_usd=sum(r["query_cost_usd"] or 0 for r in result["rows"]),
                                  dense_fallbacks=result["dense_fallbacks"])), flush=True)
            if result["status"] != "complete":
                raise SystemExit(1)


if __name__ == "__main__":
    main()
