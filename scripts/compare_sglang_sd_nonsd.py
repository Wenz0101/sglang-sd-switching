#!/usr/bin/env python3
"""Compare MBPP generations from SD-on, SD-off, and a separate NONSD engine.

The script uses the same prompts, decoding settings, and per-request seeds for
all three phases. It toggles the SD engine on port 8001, then off, and sends
the final batch to the independent NONSD engine on port 8002.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from test_sglang_sd_switch import (
    DEFAULT_DATASET,
    TestError,
    load_mbpp_prompts,
    request_json,
    stream_chat,
    wait_for_server,
)


DEFAULT_HOST = "172.16.33.142"


def wait_for_sd_state(
    base_url: str, api_key: str, enabled: bool, timeout: float
) -> None:
    """Request a transition and poll until the scheduler reports it applied."""
    deadline = time.monotonic() + timeout
    last_result = None
    while time.monotonic() < deadline:
        result = request_json(
            base_url,
            "/v1/engine/speculative_decoding",
            method="POST",
            payload={"enabled": enabled},
            api_key=api_key,
        )
        last_result = result
        if result.get("status") != "success":
            raise TestError(
                "SD toggle was rejected. Confirm that this is the modified SD "
                f"engine and runtime switching is supported. Response: {result}"
            )
        if result.get("requested_speculative_decoding_enabled") is not enabled:
            raise TestError(f"Unexpected SD toggle response: {result}")
        if result.get("speculative_decoding_enabled") is enabled:
            print(f"SD engine is now {'SD' if enabled else 'NONSD'}.")
            return
        time.sleep(0.5)
    raise TestError(
        f"Timed out waiting for SD engine to switch to "
        f"{'SD' if enabled else 'NONSD'}; last response: {last_result}"
    )


def request_batch(args: argparse.Namespace, prompts: list[dict], base_url: str):
    condition = threading.Condition()
    states = [
        {"output": "", "started": False, "done": False, "error": None}
        for _ in prompts
    ]
    threads = [
        threading.Thread(
            target=stream_chat,
            kwargs={
                "index": index,
                "prompt": item["prompt"],
                "base_url": base_url,
                "api_key": args.api_key,
                "model": args.model,
                "max_tokens": args.max_tokens,
                "timeout": args.request_timeout,
                "condition": condition,
                "states": states,
            },
            daemon=True,
        )
        for index, item in enumerate(prompts)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=args.request_timeout)

    still_running = [index + 1 for index, thread in enumerate(threads) if thread.is_alive()]
    if still_running:
        raise TestError(f"Timed out waiting for requests: {still_running}")
    errors = [
        f"request {index + 1}: {state['error']}"
        for index, state in enumerate(states)
        if state["error"]
    ]
    if errors:
        raise TestError("Streaming request failed: " + "; ".join(errors))
    return states


def write_results(path: Path, prompts: list[dict], states: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        for index, (item, state) in enumerate(zip(prompts, states), start=1):
            output_file.write(
                json.dumps(
                    {
                        "request_id": index,
                        "task_id": item["task_id"],
                        "source_row": item["source_row"],
                        "prompt": item["prompt"],
                        "output": state["output"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(DEFAULT_DATASET))
    parser.add_argument("--prompt-column", default="text")
    parser.add_argument("--id-column", default="task_id")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--sd-port", type=int, default=8001)
    parser.add_argument("--nonsd-port", type=int, default=8002)
    parser.add_argument("--model", default="Qwen3-4B")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--wait", type=float, default=600)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--output-dir", type=Path, default=Path("logs/dflash-switch/compare"))
    args = parser.parse_args()

    if args.count < 1 or args.offset < 0:
        parser.error("--count must be positive and --offset must be non-negative")
    if args.max_tokens < 1 or args.sd_port < 1 or args.nonsd_port < 1:
        parser.error("--max-tokens and ports must be positive")
    if args.wait <= 0 or args.request_timeout <= 0:
        parser.error("--wait and --request-timeout must be positive")
    if args.sd_port == args.nonsd_port:
        parser.error("--sd-port and --nonsd-port must be different")

    sd_url = f"http://{args.host}:{args.sd_port}"
    nonsd_url = f"http://{args.host}:{args.nonsd_port}"
    prompts = load_mbpp_prompts(
        args.dataset, args.prompt_column, args.id_column, args.offset, args.count
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    outputs = {
        "sd_engine_sd": args.output_dir / f"sd-engine-sd_{stamp}.jsonl",
        "sd_engine_nonsd": args.output_dir / f"sd-engine-nonsd_{stamp}.jsonl",
        "nonsd_engine": args.output_dir / f"nonsd-engine_{stamp}.jsonl",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"SD engine: {sd_url}")
    wait_for_server(sd_url, args.api_key, args.wait)
    wait_for_sd_state(sd_url, args.api_key, True, args.wait)
    print(f"Requesting {args.count} prompts from SD engine in SD mode...")
    sd_outputs = request_batch(args, prompts, sd_url)
    write_results(outputs["sd_engine_sd"], prompts, sd_outputs)
    print(f"Saved: {outputs['sd_engine_sd']}")

    wait_for_sd_state(sd_url, args.api_key, False, args.wait)
    print(f"Requesting the same {args.count} prompts from SD engine in NONSD mode...")
    switched_outputs = request_batch(args, prompts, sd_url)
    write_results(outputs["sd_engine_nonsd"], prompts, switched_outputs)
    print(f"Saved: {outputs['sd_engine_nonsd']}")

    print(f"Independent NONSD engine: {nonsd_url}")
    wait_for_server(nonsd_url, args.api_key, args.wait)
    print(f"Requesting the same {args.count} prompts from independent NONSD engine...")
    nonsd_outputs = request_batch(args, prompts, nonsd_url)
    write_results(outputs["nonsd_engine"], prompts, nonsd_outputs)
    print(f"Saved: {outputs['nonsd_engine']}")

    sd_vs_switched = sum(
        left["output"] == right["output"]
        for left, right in zip(sd_outputs, switched_outputs)
    )
    switched_vs_nonsd = sum(
        left["output"] == right["output"]
        for left, right in zip(switched_outputs, nonsd_outputs)
    )
    print(
        f"Exact output matches: SD vs switched NONSD {sd_vs_switched}/{args.count}; "
        f"switched NONSD vs separate NONSD {switched_vs_nonsd}/{args.count}."
    )


if __name__ == "__main__":
    main()
