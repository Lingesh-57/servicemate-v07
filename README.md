# ServiceMate — Group 114 | Variant V07 (Appliance Repair Service)

ServiceMate is a tool-using conversational assistant with cross-session memory built for **BITS Pilani WILP — Conversational AI (AIMLCZG521) Group Assignment 1**.

- **Domain:** Appliance Repair Service
- **Special Challenge:** Mixed-Language Customers (Hinglish + English)

---

## Repository Structure

```text
servicemate-v07/
├── .env.example              # Environment variable placeholders
├── README.md                 # Setup, run, and evaluation commands
├── requirements.txt          # Python dependencies
├── prompts/
│   └── system_prompt_v1.txt  # Versioned system prompt
├── src/
│   ├── __init__.py
│   ├── config.py             # Runtime settings & token budget config
│   ├── logger.py             # Append-only JSONL execution trace logger
│   ├── db.py                 # Synthetic database loader/saver
│   ├── tools.py              # Validated, confirmed, idempotent domain tools
│   ├── state.py              # External conversation state & checkpoints
│   ├── memory.py             # Cross-session long-term memory & forget store
│   ├── agent.py              # ReAct loop, router, token budget & Hinglish logic
│   └── cli.py                # Interactive CLI & 32-case test suite runner
├── data/
│   ├── synthetic_db.json     # Synthetic customer, appliance, slot & visit data
│   └── test_cases.json       # Fixed 32-case evaluation suite (incl. >=30% Hinglish)
└── logs/
    └── agent_trace.jsonl     # Unedited execution log for report metrics
```

---

## Setup Instructions

1. **Clone the repository and checkout the submission tag:**
   ```bash
   git clone <YOUR_GITHUB_REPO_URL>
   cd servicemate-v07
   git checkout assignment-1
   ```

2. **Create and activate a virtual environment (Python 3.11+):**
   ```bash
   python -m venv .venv
   # Linux / macOS / Git Bash:
   source .venv/bin/activate
   # Windows PowerShell:
   # .venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and fill in `LLM_BASE_URL`, `LLM_API_KEY`, and `PRIMARY_MODEL` (do not commit `.env`).

---

## Running ServiceMate

### 1. Run the Fixed 32-Case Test Suite
Executes all test cases in `data/test_cases.json` and appends all LLM and tool call traces to `logs/agent_trace.jsonl`:
```bash
python -m src.cli run-tests --test-file data/test_cases.json
```

### 2. Run an Interactive Chat Session (Cross-Session & Restart Testing)
Start Session 1 on `2026-11-15`:
```bash
python -m src.cli chat --customer-id CUST_01 --session-id sess_01 --session-date 2026-11-15 --checkpoint logs/checkpoint_sess01.json
```

Start a fresh Session 2 on a later date (`2026-11-18`) to verify long-term memory recall, preference updates, and forget behavior across restarts:
```bash
python -m src.cli chat --customer-id CUST_01 --session-id sess_02 --session-date 2026-11-18 --checkpoint logs/checkpoint_sess02.json
```

---

## Notes on Reproducibility & Privacy
- Only synthetic customer, appliance, and booking data (`CUST_01`–`CUST_03`, `APP_101`–`APP_104`, `VIS_201`–`VIS_203`) are used.
- `logs/agent_trace.jsonl` contains the unedited execution trace used to compute all metrics in `report.pdf`.
