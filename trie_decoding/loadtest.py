#!/usr/bin/env python3
import asyncio
import aiohttp
import argparse
import time
import statistics
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from itertools import product
from tabulate import tabulate


@dataclass
class LoadTestConfig:
    url: str = "http://localhost:8000/v2/models/ensemble/generate"
    concurrency: int = 10
    total_requests: int = 1000
    max_tokens: int = 15
    min_tokens: int = 0
    beam_width: int = 20
    temperature: float = 1.0
    timeout: int = 60
    queries_file: str = ""
    num_prior_queries: int = -1
    max_input_tokens: int = 0
    hide_samples: bool = False
    backend: str = "triton"
    model: str = ""
    target_rps: float = 0
    max_concurrency: int = 500
    raw_prompts: bool = False
    use_trie_mask: bool = True
    logits_post_processor_name: str = "trie_mask"


@dataclass
class RequestResult:
    latency_ms: float
    success: bool
    status_code: int = 0
    error: str = ""
    input_text: str = ""
    output_text: str = ""
    output_tokens_total: int = 0
    output_tokens_avg: float = 0
    input_tokens: int = 0
    clicked_query: str = ""


@dataclass
class LoadTestResults:
    results: list = field(default_factory=list)
    start_time: float = 0
    end_time: float = 0

    @property
    def successful(self):
        return [r for r in self.results if r.success]

    @property
    def failed(self):
        return [r for r in self.results if not r.success]

    @property
    def latencies(self):
        return [r.latency_ms for r in self.successful]

    @property
    def output_tokens_avg(self):
        return [r.output_tokens_avg for r in self.successful if r.output_tokens_avg > 0]

    @property
    def output_tokens_total(self):
        return [r.output_tokens_total for r in self.successful if r.output_tokens_total > 0]

    def percentile(self, data, p):
        if not data:
            return 0
        idx = int(len(data) * p / 100)
        return sorted(data)[min(idx, len(data) - 1)]

    def summary(self):
        duration = self.end_time - self.start_time
        total = len(self.results)
        success_count = len(self.successful)
        fail_count = len(self.failed)

        print("\n" + "=" * 70)
        print("LOAD TEST RESULTS")
        print("=" * 70)
        print(f"Total Requests:    {total}")
        print(f"Successful:        {success_count} ({100*success_count/total:.1f}%)")
        print(f"Failed:            {fail_count} ({100*fail_count/total:.1f}%)")
        print(f"Duration:          {duration:.2f}s")
        print(f"Throughput:        {total/duration:.2f} req/s")
        if self.successful:
            print(f"Successful RPS:    {success_count/duration:.2f} req/s")

        if self.latencies:
            sorted_lat = sorted(self.latencies)
            print("\n" + "-" * 50)
            print("LATENCY (ms)")
            print("-" * 50)
            print(f"  Min:      {min(sorted_lat):>10.1f}")
            print(f"  Max:      {max(sorted_lat):>10.1f}")
            print(f"  Mean:     {statistics.mean(sorted_lat):>10.1f}")
            print(f"  Median:   {statistics.median(sorted_lat):>10.1f}")
            if len(sorted_lat) > 1:
                print(f"  Stddev:   {statistics.stdev(sorted_lat):>10.1f}")
            print(f"  P50:      {self.percentile(sorted_lat, 50):>10.1f}")
            print(f"  P90:      {self.percentile(sorted_lat, 90):>10.1f}")
            print(f"  P95:      {self.percentile(sorted_lat, 95):>10.1f}")
            print(f"  P99:      {self.percentile(sorted_lat, 99):>10.1f}")

        if self.output_tokens_avg:
            sorted_avg = sorted(self.output_tokens_avg)
            total_tokens = sum(self.output_tokens_total)
            print("\n" + "-" * 50)
            print("OUTPUT TOKENS (avg per beam)")
            print("-" * 50)
            print(f"  Min:      {min(sorted_avg):>10.1f}")
            print(f"  Max:      {max(sorted_avg):>10.1f}")
            print(f"  Mean:     {statistics.mean(sorted_avg):>10.1f}")
            print(f"  Median:   {statistics.median(sorted_avg):>10.1f}")
            if len(sorted_avg) > 1:
                print(f"  Stddev:   {statistics.stdev(sorted_avg):>10.1f}")
            print(f"  P50:      {self.percentile(sorted_avg, 50):>10.1f}")
            print(f"  P90:      {self.percentile(sorted_avg, 90):>10.1f}")
            print(f"  P95:      {self.percentile(sorted_avg, 95):>10.1f}")
            print(f"  P99:      {self.percentile(sorted_avg, 99):>10.1f}")
            print(f"\n  Total (all beams): {total_tokens:>10}")
            print(f"  Tokens/s:          {total_tokens/duration:>10.1f}")

        if self.failed:
            print("\n" + "-" * 50)
            print("ERRORS")
            print("-" * 50)
            error_counts = {}
            for r in self.failed:
                error_counts[r.error] = error_counts.get(r.error, 0) + 1
            for err, count in sorted(error_counts.items(), key=lambda x: -x[1]):
                print(f"  {err}: {count}")

        print("=" * 70 + "\n")

    def print_samples(self):
        if self.successful:
            print("-" * 50)
            print("SAMPLE QUERIES & OUTPUTS")
            print("-" * 50)
            samples = random.sample(self.successful, min(3, len(self.successful)))
            for i, r in enumerate(samples, 1):
                print(f"\n[{i}] Input: {r.input_text}")
                print(f"    Latency: {r.latency_ms:.1f}ms | Tokens: {r.output_tokens_avg:.1f} avg ({r.output_tokens_total} total)")
                if r.clicked_query:
                    print(f"    Clicked: {r.clicked_query}")
                beams = r.output_text if isinstance(r.output_text, list) else [r.output_text]
                for j, beam in enumerate(beams[:25]):
                    beam_str = str(beam)[:80]
                    ellipsis = '...' if len(str(beam)) > 80 else ''
                    print(f"    Beam {j+1}: {beam_str}{ellipsis}")

                if len(beams) > 25:
                    print(f"    ... and {len(beams) - 25} more beams")
            print()


class QueryGenerator:
    USER_PRIOR_COL = "contextualInfo[name=user].rivuletUserInfo.timeseries.recentlySearchedQueries50FV1#searchQuery"
    BROWSER_PRIOR_COL = "contextualInfo[name=browser].rivuletBrowserInfo.timeseries.recentlySearchedQueries50FV1#searchQuery"
    PREFIX_COL = "clientProvidedInfo.query.prefix"
    CANDIDATES_COL = "queryCandidates"

    def __init__(self, parquet_file: str, num_prior: int = -1, max_input_tokens: int = 0, raw_prompts: bool = False):
        self.num_prior = num_prior
        self.max_input_tokens = max_input_tokens
        self.raw_prompts = raw_prompts
        self._load_parquet(parquet_file)

    def _to_list(self, val):
        if val is None:
            return []
        try:
            if hasattr(val, 'tolist'):
                return val.tolist()
            if isinstance(val, (list, tuple)):
                return list(val)
        except:
            pass
        return []

    def _extract_clicked(self, candidates) -> str:
        if candidates is None:
            return ""
        try:
            for c in self._to_list(candidates):
                if isinstance(c, dict) and c.get('attribution') == 'clicked':
                    return c.get('query', '')
        except:
            pass
        return ""

    def _load_parquet(self, filepath: str):
        import pandas as pd
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Parquet file not found: {filepath}")
        df = pd.read_parquet(filepath)
        self.prompts = []
        for _, row in df.iterrows():
            prefix = row.get(self.PREFIX_COL) or ""
            if not prefix:
                continue
            prior_queries = self._to_list(row.get(self.USER_PRIOR_COL))
            if not prior_queries:
                prior_queries = self._to_list(row.get(self.BROWSER_PRIOR_COL))
            clicked = self._extract_clicked(row.get(self.CANDIDATES_COL))
            self.prompts.append((str(prefix).strip(), prior_queries, clicked))
        if not self.prompts:
            raise ValueError(f"No valid prompts found in {filepath}")

    def _count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate_prompt(self) -> tuple:
        prefix, prior_queries, clicked = random.choice(self.prompts)
        
        if self.raw_prompts:
            return prefix, clicked
        
        if self.max_input_tokens > 0:
            selected_prior = []
            token_count = self._count_tokens(f"prior query: </s> prefix: {prefix}")
            for q in prior_queries:
                sep = ", " if selected_prior else ""
                if token_count + self._count_tokens(sep + q) > self.max_input_tokens:
                    break
                selected_prior.append(q)
                token_count += self._count_tokens(sep + q)
            prior_queries = selected_prior
        elif self.num_prior >= 0:
            prior_queries = prior_queries[:self.num_prior]
        
        prior_str = ", ".join(prior_queries) if prior_queries else ""
        return f"prior query: {prior_str} </s> prefix: {prefix}", clicked
    
    def __len__(self):
        return len(self.prompts)


def count_tokens(text) -> int:
    if not text:
        return 0
    if isinstance(text, list):
        return sum(len(str(t).split()) for t in text)
    return len(str(text).split())


def build_triton_payload(prompt: str, config: LoadTestConfig) -> dict:
    payload = {
        "text_input": prompt,
        "max_tokens": config.max_tokens,
        "beam_width": config.beam_width,
        "temperature": config.temperature,
        "bad_words": "",
        "stop_words": "",
    }
    if config.use_trie_mask:
        payload["logits_post_processor_name"] = config.logits_post_processor_name
    if config.min_tokens > 0:
        payload["min_length"] = config.min_tokens
    return payload


def build_vllm_payload(prompt: str, config: LoadTestConfig) -> dict:
    payload = {
        "prompt": prompt,
        "max_tokens": config.max_tokens,
        "temperature": config.temperature,
        "n": config.beam_width,
        "use_beam_search": True,
    }
    if config.model:
        payload["model"] = config.model
    return payload


def parse_triton_response(data: dict) -> tuple:
    output = data.get("text_output", "")
    all_beams = output if isinstance(output, list) else [str(output)] if output else []
    return all_beams


def parse_vllm_response(data: dict) -> tuple:
    choices = data.get("choices", [])
    all_beams = [c.get("text", "") for c in choices]
    return all_beams


async def send_request(
    session: aiohttp.ClientSession,
    config: LoadTestConfig,
    query_gen: QueryGenerator
) -> RequestResult:
    prompt, clicked_query = query_gen.generate_prompt()
    input_tokens = count_tokens(prompt)

    if config.backend == "vllm":
        payload = build_vllm_payload(prompt, config)
    else:
        payload = build_triton_payload(prompt, config)

    start = time.perf_counter()
    try:
        async with session.post(
            config.url,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=config.timeout)
        ) as resp:
            latency_ms = (time.perf_counter() - start) * 1000
            body = await resp.text()

            if resp.status == 200:
                try:
                    data = json.loads(body)
                    if config.backend == "vllm":
                        all_beams = parse_vllm_response(data)
                    else:
                        all_beams = parse_triton_response(data)
                    beam_token_counts = [len(str(b).split()) for b in all_beams]
                    tokens_total = sum(beam_token_counts)
                    tokens_avg = tokens_total / len(beam_token_counts) if beam_token_counts else 0
                except json.JSONDecodeError:
                    all_beams = []
                    tokens_total = 0
                    tokens_avg = 0
                return RequestResult(
                    latency_ms=latency_ms,
                    success=True,
                    status_code=resp.status,
                    input_text=prompt,
                    output_text=all_beams,
                    output_tokens_total=tokens_total,
                    output_tokens_avg=tokens_avg,
                    input_tokens=input_tokens,
                    clicked_query=clicked_query
                )
            else:
                return RequestResult(
                    latency_ms=latency_ms,
                    success=False,
                    status_code=resp.status,
                    error=f"HTTP {resp.status}: {body[:100]}"
                )

    except asyncio.TimeoutError:
        latency_ms = (time.perf_counter() - start) * 1000
        return RequestResult(latency_ms=latency_ms, success=False, error="Timeout")
    except aiohttp.ClientError as e:
        latency_ms = (time.perf_counter() - start) * 1000
        return RequestResult(latency_ms=latency_ms, success=False, error=str(e)[:100])


async def worker(
    queue: asyncio.Queue,
    session: aiohttp.ClientSession,
    config: LoadTestConfig,
    query_gen: QueryGenerator,
    results: LoadTestResults
):
    while True:
        try:
            _ = queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        result = await send_request(session, config, query_gen)
        results.results.append(result)
        queue.task_done()


async def run_load_test(config: LoadTestConfig) -> LoadTestResults:
    query_gen = QueryGenerator(config.queries_file, config.num_prior_queries, config.max_input_tokens, config.raw_prompts)
    results = LoadTestResults()
    queue = asyncio.Queue()

    for i in range(config.total_requests):
        queue.put_nowait(i)

    connector = aiohttp.TCPConnector(limit=config.concurrency, limit_per_host=config.concurrency)
    async with aiohttp.ClientSession(connector=connector) as session:
        print(f"Starting load test: {config.total_requests} requests @ concurrency {config.concurrency}")
        print(f"Backend: {config.backend}")
        print(f"Target: {config.url}")
        if config.backend == "vllm" and config.model:
            print(f"Model: {config.model}")
        print(f"Beam width / n: {config.beam_width}, Output tokens: {config.max_tokens}, Temperature: {config.temperature}")
        print(f"Parquet file: {config.queries_file} ({len(query_gen)} samples)")
        if config.max_input_tokens > 0:
            print(f"Max input tokens: {config.max_input_tokens}")
        if config.raw_prompts:
            print(f"Raw prompts: enabled (no prior query formatting)")
        else:
            prior_desc = "all" if config.num_prior_queries < 0 else str(config.num_prior_queries)
            print(f"Num prior queries: {prior_desc}")
        if not config.use_trie_mask:
            print(f"Trie mask: disabled")
        sample_prompt, sample_clicked = query_gen.generate_prompt()
        print("\nSample prompt:")
        sample_display = sample_prompt[:200] + "..." if len(sample_prompt) > 200 else sample_prompt
        print(f"  {sample_display}")
        if sample_clicked:
            print(f"  Clicked: {sample_clicked}")
        print("-" * 70)

        results.start_time = time.perf_counter()
        workers = [
            asyncio.create_task(worker(queue, session, config, query_gen, results))
            for _ in range(config.concurrency)
        ]

        total = config.total_requests
        while not queue.empty():
            completed = total - queue.qsize()
            successful = len([r for r in results.results if r.success])
            failed = len([r for r in results.results if not r.success])
            print(f"\rProgress: {completed}/{total} ({100*completed/total:.0f}%) | OK: {successful} | Fail: {failed}", end="", flush=True)
            await asyncio.sleep(0.1)

        await asyncio.gather(*workers)
        results.end_time = time.perf_counter()
        print(f"\rProgress: {total}/{total} (100%) | OK: {len(results.successful)} | Fail: {len(results.failed)}")

    return results


async def run_load_test_rps(config: LoadTestConfig) -> LoadTestResults:
    query_gen = QueryGenerator(config.queries_file, config.num_prior_queries, config.max_input_tokens, config.raw_prompts)
    results = LoadTestResults()
    in_flight = 0
    in_flight_lock = asyncio.Lock()
    
    async def rps_worker(session, idx):
        nonlocal in_flight
        async with in_flight_lock:
            in_flight += 1
        try:
            result = await send_request(session, config, query_gen)
            results.results.append(result)
        finally:
            async with in_flight_lock:
                in_flight -= 1

    connector = aiohttp.TCPConnector(limit=config.max_concurrency, limit_per_host=config.max_concurrency)
    async with aiohttp.ClientSession(connector=connector) as session:
        print(f"Starting load test: {config.total_requests} requests @ {config.target_rps} RPS target")
        print(f"Backend: {config.backend}")
        print(f"Target: {config.url}")
        if config.backend == "vllm" and config.model:
            print(f"Model: {config.model}")
        print(f"Beam width / n: {config.beam_width}, Output tokens: {config.max_tokens}, Temperature: {config.temperature}")
        print(f"Parquet file: {config.queries_file} ({len(query_gen)} samples)")
        if config.max_input_tokens > 0:
            print(f"Max input tokens: {config.max_input_tokens}")
        if config.raw_prompts:
            print(f"Raw prompts: enabled (no prior query formatting)")
        else:
            prior_desc = "all" if config.num_prior_queries < 0 else str(config.num_prior_queries)
            print(f"Num prior queries: {prior_desc}")
        if not config.use_trie_mask:
            print(f"Trie mask: disabled")
        print(f"Max concurrency cap: {config.max_concurrency}")
        sample_prompt, sample_clicked = query_gen.generate_prompt()
        print("\nSample prompt:")
        sample_display = sample_prompt[:200] + "..." if len(sample_prompt) > 200 else sample_prompt
        print(f"  {sample_display}")
        if sample_clicked:
            print(f"  Clicked: {sample_clicked}")
        print("-" * 70)

        interval = 1.0 / config.target_rps
        results.start_time = time.perf_counter()
        tasks = []
        total = config.total_requests
        
        for i in range(total):
            if in_flight >= config.max_concurrency:
                while in_flight >= config.max_concurrency:
                    await asyncio.sleep(0.001)
            
            task = asyncio.create_task(rps_worker(session, i))
            tasks.append(task)
            
            if (i + 1) % 100 == 0 or i == total - 1:
                completed = len(results.results)
                successful = len([r for r in results.results if r.success])
                failed = len([r for r in results.results if not r.success])
                elapsed = time.perf_counter() - results.start_time
                actual_rps = (i + 1) / elapsed if elapsed > 0 else 0
                print(f"\rDispatched: {i+1}/{total} | Done: {completed} | OK: {successful} | Fail: {failed} | InFlight: {in_flight} | RPS: {actual_rps:.1f}", end="", flush=True)
            
            next_dispatch = results.start_time + (i + 1) * interval
            sleep_time = next_dispatch - time.perf_counter()
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)

        await asyncio.gather(*tasks)
        results.end_time = time.perf_counter()
        print(f"\rCompleted: {total}/{total} | OK: {len(results.successful)} | Fail: {len(results.failed)}                    ")

    return results


def parse_int_list(value: str) -> list:
    return [int(x.strip()) for x in value.split(",")]


def get_default_url(backend: str) -> str:
    if backend == "vllm":
        return "http://localhost:8000/v1/completions"
    if backend == "pytorch":
        return "http://localhost:8000/v2/models/ensemble/generate"
    return "http://localhost:8000/v2/models/ensemble/generate"


def parse_float_list(value: str) -> list:
    return [float(x.strip()) for x in value.split(",")]


def main():
    parser = argparse.ArgumentParser(description="Load test LLM inference servers (Triton TensorRT-LLM or vLLM)")
    parser.add_argument("--backend", choices=["triton", "vllm", "pytorch"], default="triton", help="Backend server type (pytorch uses torch.compile)")
    parser.add_argument("--model", default="", help="Model name (required for vLLM)")
    parser.add_argument("-u", "--url", default=None, help="Server URL (auto-detected based on backend if not set)")
    parser.add_argument("-c", "--concurrency", default="10", help="Concurrent requests (comma-separated for sweep, ignored if --rps is set)")
    parser.add_argument("-r", "--rps", default=None, help="Target RPS (comma-separated for sweep, overrides --concurrency)")
    parser.add_argument("--max-concurrency", type=int, default=500, help="Max concurrent requests when using --rps mode")
    parser.add_argument("-n", "--requests", default="2000", help="Total requests (comma-separated for sweep)")
    parser.add_argument("--output-tokens", default="0", help="Output tokens to generate (0 = no min, use max=15; comma-separated for sweep)")
    parser.add_argument("--min-output-tokens", type=int, default=None, help="Minimum limit for output-tokens sweep")
    parser.add_argument("--max-output-tokens", type=int, default=None, help="Maximum limit for output-tokens sweep")
    parser.add_argument("-b", "--beam-width", default="20", help="Beam width / n for generation (comma-separated for sweep)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature for sampling (default: 1.0)")
    parser.add_argument("-q", "--queries-file", default="data/sample.parquet", help="Path to parquet file")
    parser.add_argument("-p", "--num-prior", type=int, default=-1, help="Number of prior queries (-1 = all, 0 = none, N = first N)")
    parser.add_argument("--max-input-tokens", type=int, default=0, help="Max input tokens (0 = no limit, truncates prior queries)")
    parser.add_argument("--hide-samples", action="store_true", help="Hide sample queries and outputs in results")
    parser.add_argument("--timeout", type=int, default=60, help="Request timeout in seconds")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--raw-prompts", action="store_true", help="Use prompts directly without 'prior query: ... </s> prefix:' formatting")
    parser.add_argument("--no-trie-mask", action="store_true", help="Disable trie_mask logits post processor (for generic LLM testing)")
    parser.add_argument("--logits-post-processor-name", type=str, default="trie_mask", 
                        help="Logits post processor name (default: trie_mask, options: trie_mask, trie_mask_cached, trie_mask_batched)")
    args = parser.parse_args()
    
    rps_mode = args.rps is not None

    url = args.url if args.url else get_default_url(args.backend)

    if args.seed is not None:
        random.seed(args.seed)

    requests_list = parse_int_list(args.requests)
    output_tokens = parse_int_list(args.output_tokens)
    beam_widths = parse_int_list(args.beam_width)

    if args.min_output_tokens is not None:
        output_tokens = [t for t in output_tokens if t >= args.min_output_tokens]
    if args.max_output_tokens is not None:
        output_tokens = [t for t in output_tokens if t <= args.max_output_tokens]
    if not output_tokens:
        print("Error: No output tokens remain after applying min/max limits")
        return

    if rps_mode:
        rps_targets = parse_float_list(args.rps)
        combinations = list(product(rps_targets, requests_list, output_tokens, beam_widths))
    else:
        concurrencies = parse_int_list(args.concurrency)
        combinations = list(product(concurrencies, requests_list, output_tokens, beam_widths))
    
    total_runs = len(combinations)

    if total_runs > 1:
        print(f"\n{'='*70}")
        print(f"SWEEP MODE: {total_runs} configurations")
        if rps_mode:
            print(f"  Target RPS: {rps_targets}")
        else:
            print(f"  Concurrency: {concurrencies}")
        print(f"  Requests: {requests_list}")
        print(f"  Output tokens: {output_tokens}")
        print(f"  Beam widths: {beam_widths}")
        print(f"{'='*70}\n")

    all_results = []
    for i, (rate_or_conc, reqs, output_tok, beam) in enumerate(combinations, 1):
        if total_runs > 1:
            print(f"\n{'#'*70}")
            if rps_mode:
                print(f"# RUN {i}/{total_runs}: target_rps={rate_or_conc}, requests={reqs}, output_tokens={output_tok}, beam_width={beam}")
            else:
                print(f"# RUN {i}/{total_runs}: concurrency={rate_or_conc}, requests={reqs}, output_tokens={output_tok}, beam_width={beam}")
            print(f"{'#'*70}")

        config = LoadTestConfig(
            url=url,
            concurrency=rate_or_conc if not rps_mode else 10,
            total_requests=reqs,
            max_tokens=output_tok if output_tok > 0 else 15,
            min_tokens=output_tok if output_tok > 0 else 0,
            beam_width=beam,
            temperature=args.temperature,
            queries_file=args.queries_file,
            num_prior_queries=args.num_prior,
            max_input_tokens=args.max_input_tokens,
            hide_samples=args.hide_samples,
            timeout=args.timeout,
            backend=args.backend,
            model=args.model,
            target_rps=rate_or_conc if rps_mode else 0,
            max_concurrency=args.max_concurrency,
            raw_prompts=args.raw_prompts,
            use_trie_mask=not args.no_trie_mask,
            logits_post_processor_name=args.logits_post_processor_name
        )

        if rps_mode:
            results = asyncio.run(run_load_test_rps(config))
        else:
            results = asyncio.run(run_load_test(config))
        results.summary()
        if not config.hide_samples:
            results.print_samples()
        all_results.append((config, results))

    if total_runs > 1:
        print(f"\n{'='*80}")
        print("SWEEP SUMMARY")
        print(f"{'='*80}")
        
        table_data = []
        for config, results in all_results:
            duration = results.end_time - results.start_time
            actual_rps = len(results.results) / duration if duration > 0 else 0
            p50 = results.percentile(results.latencies, 50) if results.latencies else 0
            p95 = results.percentile(results.latencies, 95) if results.latencies else 0
            p99 = results.percentile(results.latencies, 99) if results.latencies else 0
            ok_pct = 100 * len(results.successful) / len(results.results) if results.results else 0
            
            if rps_mode:
                table_data.append([
                    f"{config.target_rps:.0f}",
                    config.max_tokens,
                    config.beam_width,
                    f"{actual_rps:.1f}",
                    f"{p50:.1f}",
                    f"{p95:.1f}",
                    f"{p99:.1f}",
                    config.total_requests,
                    f"{ok_pct:.1f}%"
                ])
            else:
                table_data.append([
                    config.concurrency,
                    config.max_tokens,
                    config.beam_width,
                    f"{actual_rps:.1f}",
                    f"{p50:.1f}",
                    f"{p95:.1f}",
                    f"{p99:.1f}",
                    config.total_requests,
                    f"{ok_pct:.1f}%"
                ])
        
        if rps_mode:
            headers = ["TargetRPS", "OutTok", "Beam", "ActualRPS", "P50ms", "P95ms", "P99ms", "Reqs", "OK%"]
        else:
            headers = ["Conc", "OutTok", "Beam", "RPS", "P50ms", "P95ms", "P99ms", "Reqs", "OK%"]
        print(tabulate(table_data, headers=headers, tablefmt="simple", numalign="right", stralign="right"))
        print()


if __name__ == "__main__":
    main()
