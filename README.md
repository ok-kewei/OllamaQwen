# Local LLM Inference Patterns with Ollama & Python

A lightweight, practical reference repository demonstrating core local LLM engineering patterns using **Ollama**, **Python**, and **Pydantic**—running 100% offline on consumer GPU hardware (6 GB VRAM).


## What's Inside

| No | Script | Pattern Demonstrated | Key Concepts |
:--- |:--- | :--- | :--- |
| 1 | `streaming_chat.py` | **Multi-Turn Streaming CLI Chat** | Conversation history (`messages` state) and real-time token streaming (`stream=True`) |
| 2| `structured_extractor.py` | **Receipt & Expense JSON Extraction** | Nested **Pydantic** schemas (`ExpenseReceipt`, `ReceiptItem`) and `Literal` category classification via constrained JSON decoding |
| 3|`tool_calling_agent.py` | **Local Function / Tool Calling** | Giving a local model access to Python system tools and handling the tool-call execution loop |

---
## Result: Sample Output

### Structured Receipt Extraction (`structured_extractor.py`)
Running `uv run structured_extractor.py` parses raw receipt text into a validated Pydantic model and saves a copy to `output/extracted_receipt.json`:

```json
{
  "merchant": "KOPI & TOAST CAFE - Bugis Junction",
  "date": "2026-12-03",
  "currency": "SGD",
  "category": "Food & Dining",
  "items": [
    {
      "name": "Kaya Butter Toast Set",
      "quantity": 2,
      "price": 9.6
    },
    {
      "name": "Iced Kopi C Kosong",
      "quantity": 1,
      "price": 2.4
    },
    {
      "name": "Soft Boiled Eggs (2 pcs)",
      "quantity": 1,
      "price": 2.2
    }
  ],
  "total_amount": 14.2
}
```

### Local Tool Calling (`tool_calling_agent.py`)
Running `uv run 03_tool_calling_agent.py` lets the local model invoke Python functions and summarize the results:

```text
[Tool Call] get_disk_usage({'path': '/'})
[Tool Output] Path: / | Total: 467 GB, Used: 142 GB, Free: 325 GB

[Tool Call] get_system_info({})
[Tool Output] OS: Linux 6.8.0-49-generic (x86_64), Python: 3.12.7

AI: You are running Linux (x86_64) with Python 3.12.7, and you have 325 GB of free disk space remaining out of 467 GB on '/'.
```



## Why Run LLMs Locally with Ollama?

Cloud APIs (OpenAI, Anthropic, Gemini) are ideal for complex reasoning at scale, but running quantized models locally via **Ollama** unlocks key advantages for developer workflows and privacy-sensitive workloads:

- **100% Data Privacy**: Sensitive documents (like financial receipts in `02_structured_extractor.py` or internal logs) never leave your machine—making local inference ideal for PDPA/GDPR compliance and air-gapped environments.
- **Zero Per-Token API Cost**: Prototype, run batch extraction jobs, and iterate on prompts unlimited times without worrying about API rate limits or surprise billing.
- **Offline & Low-Latency Execution**: Works without an internet connection and eliminates network round-trip latency once the model weights are loaded into GPU VRAM.
- **Drop-In API Compatibility**: Ollama exposes both a native REST/Python SDK (`127.0.0.1:11434`) and an OpenAI-compatible `/v1` endpoint, allowing seamless switching between local development and cloud production models.


## Hardware & Model Selection Notes

Running local models on a **6 GB VRAM laptop GPU** requires balancing model size and context window to prevent Linux Out-of-Memory (OOM) kills:
- **Selected Model**: `qwen3.5:4b` (or `qwen2.5:3b`) — fits comfortably inside 6 GB VRAM alongside desktop applications while maintaining strong JSON schema adherence and tool-calling reliability.
- **Context Window Tuning**: Configured `OLLAMA_CONTEXT_LENGTH=8192` in `ollama.service` to prevent KV-cache memory spikes during multi-turn sessions.

---

## Quick Start

1. **Install Ollama & pull the model**
   ```bash
   ollama pull qwen3.5:4b
   ```

2. **Install Python dependencies**
   ```bash
   uv sync
   ```
   *(Requires `ollama` and `pydantic`)*

3. **Run any example script**
   ```bash
   uv run streaming_chat.py
   uv run structured_extractor.py
   uv run tool_calling_agent.py
   ```

---

## Tech Stack

- **[Ollama](https://ollama.com)** — Local LLM runtime (`127.0.0.1:11434`)
- **[Ollama Python SDK](https://github.com/ollama/ollama-python)** — Streaming, structured outputs, and tool calling
- **[Pydantic](https://pydantic.dev)** — JSON schema generation and strict output validation
- **[uv](https://astral.sh)** — Python dependency and environment management
