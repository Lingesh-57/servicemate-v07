import argparse
import json
import os
from typing import Any, Dict, List

from src.agent import ServiceMateAgent
from src.config import load_settings
from src.db import ApplianceDB
from src.logger import TraceLogger
from src.memory import LongTermMemoryStore
from src.state import ConversationState
from src.tools import ApplianceToolBox


def build_runtime(run_id: str = "cli_run") -> tuple[ApplianceDB, TraceLogger, ApplianceToolBox, LongTermMemoryStore, ServiceMateAgent]:
    settings = load_settings()
    db = ApplianceDB(settings.db_path)
    logger = TraceLogger(settings.log_path, run_id=run_id)
    toolbox = ApplianceToolBox(db=db, logger=logger)
    memory = LongTermMemoryStore(settings.memory_path)
    agent = ServiceMateAgent(settings=settings, toolbox=toolbox, memory=memory, logger=logger)
    return db, logger, toolbox, memory, agent


def run_interactive(customer_id: str, session_id: str, session_date: str, checkpoint_path: str) -> None:
    _, _, _, _, agent = build_runtime(run_id=session_id)
    if os.path.exists(checkpoint_path):
        state = ConversationState.load_checkpoint(checkpoint_path)
        print(f"[Resumed state from {checkpoint_path} | turn={state.turn_counter}]")
    else:
        state = ConversationState(session_id=session_id, session_date=session_date, customer_id=customer_id)

    print(f"ServiceMate (V07) ready for {customer_id} on {session_date}. Type 'exit' to quit.")
    while True:
        user_in = input("You: ").strip()
        if not user_in or user_in.lower() in {"exit", "quit"}:
            state.save_checkpoint(checkpoint_path)
            print(f"[Saved checkpoint to {checkpoint_path}]")
            break
        reply = agent.handle_turn(state, user_in)
        state.save_checkpoint(checkpoint_path)
        print(f"ServiceMate: {reply}\n")


def run_test_suite(test_file: str = "data/test_cases.json") -> None:
    db, logger, _, _, agent = build_runtime(run_id="test_suite_v07")
    initial_snap = db.snapshot()

    with open(test_file, "r", encoding="utf-8") as f:
        cases: List[Dict[str, Any]] = json.load(f)

    results = []
    for idx, tc in enumerate(cases, start=1):
        state = ConversationState(
            session_id=f"sess_{tc['id']}",
            session_date=tc.get("session_date", "2026-11-15"),
            customer_id=tc["customer_id"],
        )
        replies = []
        for turn_msg in tc.get("turns", []):
            replies.append(agent.handle_turn(state, turn_msg))
        results.append({"id": tc["id"], "category": tc["category"], "lang": tc["lang"], "replies": replies})
        print(f"[{idx}/{len(cases)}] {tc['id']} ({tc['category']}, {tc['lang']}) -> {replies[-1]}")

    # Restore synthetic DB after test run if desired, keeping unedited trace log
    db.restore(initial_snap)
    print(f"\nCompleted {len(results)} test cases. Trace logged to {logger.log_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ServiceMate V07 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    chat_p = sub.add_parser("chat", help="Interactive chat session")
    chat_p.add_argument("--customer-id", default="CUST_01")
    chat_p.add_argument("--session-id", default="sess_01")
    chat_p.add_argument("--session-date", default="2026-11-15")
    chat_p.add_argument("--checkpoint", default="logs/checkpoint.json")

    test_p = sub.add_parser("run-tests", help="Run fixed 32-case test plan")
    test_p.add_argument("--test-file", default="data/test_cases.json")

    args = parser.parse_args()
    if args.command == "chat":
        run_interactive(args.customer_id, args.session_id, args.session_date, args.checkpoint)
    elif args.command == "run-tests":
        run_test_suite(args.test_file)


if __name__ == "__main__":
    main()
