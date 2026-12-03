# Local LLM Inference with Qwen in Ollama

Practical local LLM workflows (streaming chat, Pydantic structured extraction, and tool calling) running **Qwen3.5** locally via **Ollama** and **Python** on consumer GPU hardware (6 GB VRAM).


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

Running LLMs locally with **Ollama** offers several benefits, especially for development and privacy-sensitive workloads:

- **Data Privacy:** Keep sensitive documents and data on your local machine.
- **No API Costs:** Experiment and run batch tasks without per-token cloud API charges.
- **Offline Access:** Run models without an internet connection after downloading them.
- **Easy Integration:** Use Ollama's REST API or OpenAI-compatible `/v1` endpoint to integrate local models into applications.
- **Local Inference:** Avoid external network round trips, with performance depending on your hardware and model size.
- **Efficient Model Deployment:** Run quantized LLMs with reduced memory requirements, making it possible to deploy larger models on consumer hardware with limited RAM or GPU memory.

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
