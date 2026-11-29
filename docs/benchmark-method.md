# Benchmark method

## Single user (`scripts/benchmark_beam.py`)

- **Requests:** OpenAI chat completions, streamed, temperature 0, seed 0, one request at a time. Every request gets a
  fresh `cache_salt`, and the script fails if any response reports cached prompt tokens.
- **Thinking off:** `reasoning_effort: "minimal"`, `chat_template_kwargs: {"enable_thinking": false}`,
  `thinking_token_budget: 0` (`configs/thinking-off-request.json`). With `--require-zero-reasoning` the script fails if
  any response has reasoning tokens or text.
- **Decode:** one prose prompt (83 tokens) and one code prompt (77 tokens), 512 tokens each with `ignore_eos`, so every
  run generates exactly 512. Rate = tokens after the first streamed chunk ÷ time from first to last chunk. It counts
  every generated token.
- **Prefill:** the opening of *The Federalist Papers*, trimmed by binary search until the tokenized chat prompt reaches
  4K, 32K and 128K tokens (our runs landed on 4,097, 32,768 and 131,072), 16 output tokens. One warm-up per size, then the measured repeats.
  - *Server rate* = prompt tokens ÷ the change in vLLM's `request_prefill_time_seconds_sum` metric.
  - *Client rate* = prompt tokens ÷ time to first streamed token, as a user would feel it.
- **Repeats:** five for the headline numbers (three in Stage 1). We report the median and keep the full range.
- **Corpus:** Project Gutenberg eBook #1404, plain text. Our copy is 1,186,849 bytes with SHA-256
  `0b92fadc9d7afd767eefd27805a20e44417ff26d1fb2f964229f39dcc7b2a65d`. Gutenberg sometimes revises headers, so yours may
  differ slightly. Prompts come from the start of the file, so small header changes shift the text a little.
- **Hygiene:** nothing else running on the cluster, no file transfers during or just before the run, a fresh boot for
  each configuration.

## Eight users

Eight distinct tasks per category (prose and code), all eight sent together, 512 forced tokens each, three cohorts per
category. We recorded total throughput while all eight were decoding, whole-cohort throughput, per-user rates,
inter-token time and time to first visible token, and checked vLLM's running/waiting gauges to confirm all eight
were active with none queued. That harness depends on our internal prompt sets and audit tooling, so it isn't
included. The single-user harness is.

## Quality

- **Functional:** the 131 functional API tests from Reflection's
  [beam-verifier](https://github.com/reflection-oss/beam-verifier) at commit `9f5818a6`, run against the live
  endpoint.
- **AIME:** beam-verifier's AIME runner and scorer, unchanged, on the 30 problems of `math-ai/aime26`, maximum
  reasoning, temperature 0.7, top-p 0.99, seed 0, 32,768-token cap. Run once with one user and once with eight
  concurrent.
- **Smoke and canaries:** our own 11-item smoke test plus reasoning and 32K/128K retrieval canaries. Not included;
  they're specific to our project's tooling.

## Limits

Five repeats on sequential boots can't separate small effects from boot-to-boot variation. Within one five-run set, individual runs
spread by up to about 8% (for example 36.87–41.19 tok/s around a 39.95 median). Treat any single change under about 3% as unproven.
