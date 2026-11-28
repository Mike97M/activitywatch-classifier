# ActivityWatch Gemma Classifier

Categorizes [ActivityWatch](https://activitywatch.net/) window and browser events locally. I built this because ActivityWatch's built-in regex rules weren't usually enough on their own, and I kept ending up with 40-50% unknown categories each day.

A fast `scikit-learn` classifier handles routine events in a few milliseconds. When it isn't confident enough, it falls back to a local **Gemma 4 E2B** model and learns from the result so it doesn't have to ask twice.

![ActivityWatch Gemma Classifier web UI](docs/screenshot.png)

## How it works

```
ActivityWatch buckets (window / web)
        │  read-only
        ▼
Feature extractor (app, title, domain)
        │
        ▼
Fast classifier (TF-IDF + SGDClassifier)
        │
   confident? ── yes ──► keep label
        │
        no (< threshold, default 0.60)
        ▼
Gemma 4 E2B (local llama-server or OpenAI-compatible API)
        │
        ├──► add to training set & retrain fast model
        ▼
Write enriched event to target bucket (aw-classifier-categorized)
```

- Your raw buckets (`aw-watcher-window_*`, `aw-watcher-web-*`) are read-only. Classified events go into a separate `aw-classifier-categorized` bucket (with `category`, `confidence`, `classified_by`, and `reasoning` fields attached) that you can delete and regenerate whenever you want.
- After a run, it syncs its category tree into ActivityWatch's `classes`, `category_sets`, and `active_set_ids` settings. Before doing this the first time, it backs up your existing settings to `data/aw_categories_backup.json` (you can restore them by POSTing each key back to `/api/0/settings/<key>`).
- High-confidence Gemma labels, along with any one-click corrections you make in the web UI, get added to the training set so the fast classifier picks up your habits over time.
- Before saving anything to the training set or target bucket, [anonymizer.py](anonymizer.py) strips common PII and secrets (emails, phone numbers, IPs/MACs, usernames, hostnames, home paths, search queries, API keys, URL tokens, and bank/card numbers). In training samples, chat and email window titles are also masked down to generic keywords like `meeting` or `inbox` (the target bucket keeps the real titles). You can add custom terms like your name or machine names with `ANONYMIZER_EXTRA_TERMS="Jane Doe,janedoe42,my-laptop"`, and existing training data is re-scrubbed automatically on load.

### Example output & categories

An event written to `aw-classifier-categorized` keeps the original fields (`app`, `title`, `url`) and adds the classification metadata:

```json
{
  "app": "Brave-browser",
  "title": "Pull Request #42 - my-repo - Brave",
  "url": "https://github.com/org/my-repo/pull/42",
  "category": "Development",
  "subcategory": "Git & Code Review",
  "full_category": "Development > Git & Code Review",
  "category_hierarchy": ["Development", "Git & Code Review"],
  "confidence": 0.96,
  "classified_by": "gemma_e2b (llama_server)",
  "reasoning": "Reviewing a GitHub pull request",
  "source_bucket": "aw-watcher-web-brave_myhost"
}
```

Out of the box, events are sorted into 14 top-level categories (see `DEFAULT_TAXONOMY` in [config.py](config.py), or edit categories in the web UI Settings):

- **Development**: `Coding & IDE`, `DevOps & Terminal`, `Git & Code Review`, `Documentation & API`, `Debugging & Testing`
- **Communication**: `Team Chat`, `Email`, `Calls & Meetings`
- **Browsing & Research**: `Search & Exploration`, `AI & Research`, `Technical Articles & Papers`, `Shopping & E-Commerce`
- **Productivity & Planning**: `Notes & Knowledge Base`, `Task & Project Management`, `Docs & Spreadsheets`
- **Media & Entertainment**: `Video & Streaming`, `Music & Audio`, `Gaming`
- **System & Admin**: `OS & Desktop Settings`, `Hardware & System Monitor`, `Package Management`
- Plus **Career & Jobs**, **Education & Learning**, **Finance & Banking**, **Travel & Navigation**, **Health & Fitness**, **Home & Personal Admin**, **Social Media**, and **Uncategorized**.

## Running Gemma locally

By default, nothing leaves your machine. Two backends are supported:

- `llama_server` (default) downloads a pinned, SHA256-verified `llama-server` binary from official `llama.cpp` releases into `bin/` and manages the process for you (4 parallel slots, using token logprobs for confidence). No Docker required.
- `openai_compatible` points at any `/v1/chat/completions` endpoint (a remote `llama-server`, vLLM, LM Studio, etc.) configured via the UI settings or `OPENAI_COMPATIBLE_URL`, `OPENAI_API_KEY`, and `GEMMA_MODEL`.

If the LLM backend isn't reachable, a built-in rule heuristic labels events instead. Those fallback labels are never added to the training set.

### GPU & remote server options

- If `/dev/dri/renderD*` is present, the app grabs the Vulkan build of `llama.cpp` and offloads the model to the GPU (on an Intel Arc iGPU, prompt processing runs at ~1800 tok/s vs. ~425 tok/s across 12 CPU threads). You can tune this with `LLAMA_BACKEND=cpu|vulkan`, `LLAMA_GPU_LAYERS` (default `99`), `LLAMA_THREADS` / `LLAMA_THREADS_BATCH` (defaults `8` / `12`, capped at core count), and `LLAMA_CACHE_RAM_MIB` (default `1024`).
- If you already have `llama-server` running somewhere else, set `LLAMA_SERVER_URL=http://host:port` instead of letting the app spawn its own. This is useful if the app runs inside a VM without GPU passthrough while `llama-server` runs on the host (e.g. `LLAMA_SERVER_URL=http://host.lima.internal:8088`).

## Getting started

You'll need [uv](https://docs.astral.sh/uv/) and a running ActivityWatch instance.

### 1. Install dependencies

```bash
uv sync
```

### 2. Download the Gemma weights

```bash
# Standard Q4_K_M quantization (~3.1 GB), placed in models/
uv run python main.py download-gemma --variant standard

# Or the smaller Q3_K_M quantization (~2.5 GB)
uv run python main.py download-gemma --variant light
```

*(You can also download the model from the Settings tab in the web UI.)*

### 3. Start the web UI

```bash
uv run python main.py serve
```

Open [http://localhost:5000](http://localhost:5000), pick the source buckets you want to classify, adjust the confidence threshold if needed, and start a run.

By default the server binds to `127.0.0.1`. To access it from another machine on your network, set `WEB_HOST=0.0.0.0` and list the allowed hostnames/IPs in `WEB_ALLOWED_HOSTS` (e.g. `WEB_ALLOWED_HOSTS=localhost,127.0.0.1,192.168.1.20`). There's no authentication, so only expose it on a trusted network.

### 4. CLI usage

If you don't want the web UI, you can run everything from the terminal:

```bash
# Check ActivityWatch connection, classifier state, and local model status
uv run python main.py status

# Classify events from specific buckets
uv run python main.py run \
  --source aw-watcher-window_<hostname> aw-watcher-web-brave_<hostname> \
  --target aw-classifier-categorized \
  --limit 200 \
  --threshold 0.60 \
  --backend llama_server
```

## Benchmarking & tests

`bench/cases.jsonl` has 146 synthetic labeled activities (~4 per subcategory, including URLs). The benchmark runs them through the full pipeline (`anonymizer → rules → LLM`) and prints rule vs. LLM accuracy, latency, and precision at different confidence cutoffs:

```bash
uv run python bench/run_benchmark.py                 # default JSON mode
uv run python bench/run_benchmark.py --mode options  # option-probability readout
uv run python bench/run_benchmark.py --corrections   # include your local UI corrections
```

`bench/decision_models.py` tests small decision classifiers (JevK5-Lite, Laya) against the same cases; check its docstring for setup since `torch` and `transformers` aren't installed in the main project environment.

To run the test suite:

```bash
uv run pytest tests/ -v
```

## License

Released under the [MIT License](LICENSE).

### Third-party licenses

Model weights and `llama-server` binaries are downloaded on demand and aren't redistributed in this repo. External tools, weights, and libraries keep their own licenses:

| Component | How it's used | License |
|---|---|---|
| [ActivityWatch](https://activitywatch.net/) | Local REST API (no code bundled) | MPL-2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`) | Prebuilt binary downloaded into `bin/` | MIT |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) (GGUF by Unsloth) | Weights downloaded into `models/` | Apache-2.0 |
| FastAPI, Pydantic, pytest | Python dependencies ([`pyproject.toml`](pyproject.toml)) | MIT |
| Uvicorn, scikit-learn, NumPy, SciPy, HTTPX, joblib | Python dependencies ([`pyproject.toml`](pyproject.toml)) | BSD-3-Clause |
| Requests, python-multipart, huggingface-hub | Python dependencies ([`pyproject.toml`](pyproject.toml)) | Apache-2.0 |
| Tailwind CSS, Chart.js | Web UI (loaded from CDN) | MIT |
| Font Awesome Free | Web UI icons (loaded from CDN) | Icons CC BY 4.0, fonts SIL OFL 1.1, code MIT |

If you swap in a different GGUF or point `openai_compatible` at another model, that model's license applies instead.
