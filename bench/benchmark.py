#!/usr/bin/env python3
"""Concurrency benchmark for llomo (and any compatible server).

llomo's reason to exist is *concurrent* serving on a CPU box — continuous
batching, paged KV and prefix caching — which is exactly where one-stream-at-a-
time servers struggle. This script measures that: it fires many requests at a
running server with a fixed concurrency level and reports aggregate throughput
and latency percentiles.

Stdlib only (urllib + threads), so it runs in the same venv as the server with
no extra installs.

Examples
--------
    # Start a server first (./start.sh), then:
    python bench/benchmark.py --concurrency 8 --requests 64 --max-tokens 128

    # Measure time-to-first-token under load (streaming):
    python bench/benchmark.py --concurrency 8 --requests 64 --stream

    # Show the prefix-cache win: every request shares one long system prompt.
    python bench/benchmark.py --concurrency 8 --requests 64 --shared-prefix

    # Point at any llomo-native server (e.g. to compare boxes/configs):
    python bench/benchmark.py --url http://other-host:8000
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Optional

# A long-ish shared preamble so --shared-prefix actually exercises prefix reuse.
SHARED_PREFIX = (
    "You are a meticulous assistant. Follow the user's instructions exactly, "
    "be concise, cite assumptions, and never invent facts. " * 12
)

PROMPTS = [
    "Explain what a KV cache is and why it matters for LLM inference.",
    "Write a haiku about slow computers finally going fast.",
    "List three reasons CPU inference is memory-bandwidth bound.",
    "Summarize continuous batching in two sentences.",
    "What is speculative decoding and when does it help?",
    "Describe paged attention to a backend engineer.",
]


@dataclass
class Result:
    ok: bool
    latency: float           # wall time for the whole request
    ttft: Optional[float]    # time to first token (streaming only)
    output_tokens: int
    error: str = ""


def _build_body(args, i: int) -> dict:
    prompt = PROMPTS[i % len(PROMPTS)]
    if args.shared_prefix:
        prompt = SHARED_PREFIX + "\n\n" + prompt
    return {
        "prompt": prompt,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "stream": args.stream,
        # vary nothing else so runs are comparable
    }


def _one_request(args, i: int) -> Result:
    url = f"{args.url.rstrip('/')}/generate"
    body = json.dumps(_build_body(args, i)).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"content-type": "application/json"}
    )
    start = time.perf_counter()
    try:
        if args.stream:
            return _read_stream(req, start)
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        latency = time.perf_counter() - start
        usage = payload.get("usage", {})
        return Result(True, latency, None, int(usage.get("output_tokens", 0)))
    except Exception as exc:  # noqa: BLE001 - report, don't crash the run
        return Result(False, time.perf_counter() - start, None, 0, str(exc))


def _read_stream(req, start: float) -> Result:
    ttft: Optional[float] = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("delta"):
                if ttft is None:
                    ttft = time.perf_counter() - start
                tokens += 1  # one streamed delta ~= one decode output
            if chunk.get("finished"):
                break
    return Result(True, time.perf_counter() - start, ttft, tokens)


def _pct(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, int(round(q / 100.0 * (len(s) - 1))))
    return s[k]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="llomo concurrency benchmark")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--concurrency", type=int, default=8, help="parallel in-flight requests")
    p.add_argument("--requests", type=int, default=64, help="total requests to send")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (enables spec decode)")
    p.add_argument("--stream", action="store_true", help="measure time-to-first-token")
    p.add_argument("--shared-prefix", action="store_true", help="all requests share a long prefix")
    p.add_argument("--timeout", type=float, default=300.0)
    args = p.parse_args(argv)

    # Sanity-check the server is up.
    try:
        with urllib.request.urlopen(f"{args.url.rstrip('/')}/health", timeout=5) as r:
            r.read()
    except Exception as exc:  # noqa: BLE001
        print(f"[bench] cannot reach {args.url} — is the server running? ({exc})")
        return 1

    print(f"[bench] {args.requests} requests @ concurrency {args.concurrency} "
          f"-> {args.url}  (max_tokens={args.max_tokens}, "
          f"{'stream' if args.stream else 'non-stream'}, "
          f"{'shared-prefix' if args.shared_prefix else 'varied'})")

    results: List[Result] = []
    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(_one_request, args, i) for i in range(args.requests)]
        for fut in as_completed(futures):
            results.append(fut.result())
    wall = time.perf_counter() - wall_start

    ok = [r for r in results if r.ok]
    failed = [r for r in results if not r.ok]
    total_tokens = sum(r.output_tokens for r in ok)
    latencies = [r.latency for r in ok]
    ttfts = [r.ttft for r in ok if r.ttft is not None]

    print("\n=== results ===")
    print(f"  completed         {len(ok)}/{len(results)}"
          + (f"  ({len(failed)} failed)" if failed else ""))
    print(f"  wall time         {wall:.2f}s")
    print(f"  throughput        {len(ok) / wall:.2f} req/s")
    print(f"  output tokens     {total_tokens}")
    print(f"  token throughput  {total_tokens / wall:.1f} tok/s (aggregate)")
    if latencies:
        print(f"  latency  p50/p90/p99   "
              f"{_pct(latencies,50):.2f} / {_pct(latencies,90):.2f} / {_pct(latencies,99):.2f} s")
        print(f"  latency  mean/max      "
              f"{statistics.mean(latencies):.2f} / {max(latencies):.2f} s")
    if ttfts:
        print(f"  TTFT     p50/p90/p99   "
              f"{_pct(ttfts,50):.3f} / {_pct(ttfts,90):.3f} / {_pct(ttfts,99):.3f} s")
    if failed:
        print(f"\n  first error: {failed[0].error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
