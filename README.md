# decision-rag · Do decision models beat a cross-encoder inside a RAG pipeline?

[![CI](https://github.com/AlejandroRodriguezCervera/decision-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/AlejandroRodriguezCervera/decision-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AlejandroRodriguezCervera/decision-rag/blob/main/notebooks/gpu_benchmark.ipynb)

Decision models are a new kind of model: they read some evidence and a closed question and
return a probability for each answer in a single pass, without generating text. A RAG pipeline
is full of closed questions, so this project hands them three and measures whether they earn
their place:

1. **Reranking.** Which of the retrieved passages answers the question?
2. **Routing.** Which law should be searched, or none of them?
3. **Abstention.** Is the evidence good enough to answer at all?

Accuracy is only half of it. If a pipeline acts on a probability, that probability has to mean
something, so calibration, latency and cost are measured next to ranking quality.

<!-- RESULTS -->
> **Status:** the benchmark, the baselines and the evaluation code are ready. The full GPU run
> is pending and its results will be added here.
<!-- /RESULTS -->

## Benchmark

| | Spanish law (BOE) | Spanish Wikipedia (NoMIRACL) |
|---|---|---|
| Answerable questions | 180 | 200 |
| Unanswerable questions | 60 out of scope + 155 with the right article removed | 200 where no passage is relevant |
| Candidates per question | 10 articles from hybrid search (BM25 + e5) | 10 passages |
| Labels | One gold article per question, checked against the text | Human annotators, every passage |

The law corpus comes from [boe-legal-rag](https://github.com/AlejandroRodriguezCervera/boe-legal-rag):
12 consolidated laws, 2,394 articles. Hybrid search puts the right article among the 10
candidates in 155 of the 180 answerable questions, which caps what any reranker can do.

The **right-article-removed** cases are paired counterfactuals: same question, same neighbours,
but the article that answers it is gone. They are much harder to refuse than an off-topic
question, because everything left looks relevant.

The second corpus, the Spanish test split of [NoMIRACL](https://huggingface.co/datasets/miracl/nomiracl),
checks that conclusions are not specific to one domain or to my own labels.

Candidates are frozen in [`data/`](data/), so every model ranks exactly the same lists.

## Models

| Model | Kind | Size | Runs on |
|---|---|---|---|
| [mMiniLM mMARCO](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) | Cross-encoder, used in boe-legal-rag | 118M | CPU |
| [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Cross-encoder, strong baseline | 568M | CPU / GPU |
| [LiquidAI d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) | Decision model | 0.6B | CPU / GPU |
| [LiquidAI d1-2B](https://huggingface.co/LiquidAI/d1-2B) | Decision model | 2B | CPU / GPU |
| [Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | Decision model | 8.5B, 8-bit | GPU |
| Gemini Decision 2 | Decision model, API | | Google API |

Open decision models are served with [llama.cpp](https://github.com/ggml-org/llama.cpp) through
its `/v1/systemone` endpoint. vLLM, SGLang and `transformers serve` expose the same one, so
switching server is a matter of changing `SYSTEM_ONE_URL`.

## Method

- **Two ways of asking.** *Pointwise*: one yes/no question per passage. *Listwise*: one choice
  among the ten passages plus "none of them", which gives an abstention signal for free.
- **One prompt per task**, the same for every decision model, never tuned on these results. The
  listwise prompt was changed once, before any measured run, because one model silently truncated
  passages placed in the options; they now go in the shared state.
- **Ranking**: nDCG@10, MRR@10, Hit@1, with bootstrap intervals over questions and paired
  differences against each cross-encoder.
- **Calibration**: expected calibration error with equal-mass bins and Brier score, raw and after
  Platt scaling. Scaling is fitted out of fold and grouped by question.
- **Abstention**: AUROC for "some passage answers this", and the share of questions that can be
  answered while keeping the error rate under 10% or 20%.
- **Cascade**: only the questions where the small cross-encoder is least sure go to the 8B model,
  compared against escalating at random.
- **Latency**: one question at a time, all models on the same machine.

## Reproduce

```bash
make install     # uv environment with models and dev tools
make report      # tables and figures from the stored raw scores, no model needed
make test
```

To run the models, open the [Colab notebook](notebooks/gpu_benchmark.ipynb) on a free T4, or
start any compatible server and score one task at a time:

```bash
llama-server -hf LiquidAI/d1-2B-GGUF:Q8_0 -c 8192 -b 8192 -ub 8192 -np 1
decision-rag run --model d1-2b --task pointwise --corpus boe
```

Runs are resumable and store one JSON line per question in `results/raw/`. Scores measured on a
4-core CPU are kept apart in `results/raw_cpu/`, so latencies from different machines never mix. For Gemini, set
`GEMINI_API_KEY` and use `--model gemini-decision-2`; send only public text through a free-tier key.

## Structure

```
data/                    frozen questions and candidate passages
notebooks/               GPU benchmark for Colab
scripts/                 how each corpus was built, out-of-scope questions
src/decision_rag/
  tasks.py               the three decisions as typed questions
  deciders/              cross-encoders, System One client, Gemini client
  run.py                 resumable scoring
  metrics.py, calibration.py, report.py, figures.py
tests/
```

## Limitations

- The law questions have a single gold article and were written by one person with LLM assistance.
  Out-of-scope questions were also drafted with LLM assistance.
- A removed article may be partly covered by another one, so some counterfactuals are not strictly
  unanswerable.
- Nemotron runs quantised to 8 bits.

## Data and licences

Legislation © Agencia Estatal Boletín Oficial del Estado, reused under its
[open data conditions](https://www.boe.es/informacion/aviso_legal/index.php#reutilizacion).
NoMIRACL is Apache-2.0 (Thakur et al., 2024); its passages come from Wikipedia (CC BY-SA).
Code is MIT. Educational project, not legal advice.
