# LLM File Assistant

A small assignment project demonstrating LLM function calling / tool use over
local file-system operations, applied to a folder of resumes.

## What's here

- `fs_tools.py` — four standalone file tools: `read_file`, `list_files`,
  `write_file`, `search_in_file`. Support `.pdf`, `.txt`, `.docx`.
- `llm_file_assistant.py` — wires those tools up to Gemini (Google AI) via
  function calling, so the model decides which tool to call and with what
  arguments based on a natural-language query.
- `resumes/` — 8 dummy resumes (mixed `.txt`, `.docx`, `.pdf`) for testing.
- `requirements.txt` — Python dependencies.

## Setup

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows (cmd/PowerShell)
   # source .venv/Scripts/activate # Windows (Git Bash)
   # source .venv/bin/activate     # macOS/Linux
   pip install -r requirements.txt
   ```

2. Get a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey),
   then open the `.env` file in this folder and replace the placeholder:

   ```
   GEMINI_API_KEY=your-api-key-here
   ```

   `llm_file_assistant.py` loads `.env` automatically via `python-dotenv`.
   (`.env` is already in `.gitignore` — never commit your real key.)

   Optionally override the model (default `gemini-3.5-flash-lite`) by adding
   a line to `.env`:

   ```
   GEMINI_MODEL=gemini-3.5-pro
   ```

## Usage

### Part A — file tools directly

```python
from fs_tools import read_file, list_files, write_file, search_in_file

list_files("resumes", extension=".pdf")
read_file("resumes/resume_john_doe.txt")
search_in_file("resumes/resume_john_doe.txt", "Python")
write_file("output/notes.txt", "hello")
```

### Part B — LLM-driven assistant

Interactive chat:

```bash
python llm_file_assistant.py
```

Single query:

```bash
python llm_file_assistant.py "Read all resumes in the resumes folder"
python llm_file_assistant.py "Find resumes mentioning Python experience"
python llm_file_assistant.py "Create a summary file for resume_john_doe.txt"
```

Each run prints the tool calls Gemini makes (name + arguments) and a preview
of each tool's result, followed by the model's final natural-language answer,
so you can see the tool-calling loop in action.

## How tool calling works here

1. The user's query plus tool schemas (`TOOLS` in `llm_file_assistant.py`) are
   sent to Gemini.
2. If Gemini decides a tool is needed, it returns a `function_call` part with
   the tool name and arguments instead of a final answer.
3. `run_tool()` dispatches that call to the matching function in `fs_tools.py`
   and the result is sent back to Gemini as a `function_response` part.
4. This repeats (e.g. `list_files` → several `search_in_file` calls) until
   Gemini has enough information to respond with plain text.

Automatic function calling is explicitly disabled
(`AutomaticFunctionCallingConfig(disable=True)`) so the call/result loop stays
visible and under our control, rather than being handled silently inside the
SDK.

## Scope

The assistant is restricted to file/resume operations via its system prompt
(`SYSTEM_PROMPT` in `llm_file_assistant.py`). General knowledge or off-topic
questions (e.g. "Where is the Taj Mahal?") are politely declined rather than
answered from the model's own knowledge:

```bash
python llm_file_assistant.py "Where is the Taj Mahal located?"
# assistant> I cannot answer general knowledge questions outside of file and
# resume operations. ... you can ask me to: list all resume files, search for
# a keyword inside a resume, read a file's content, or create a summary.
```

## Error handling

All four tools return a dict (or list of dicts) rather than raising — missing
files, unsupported extensions, and bad directories come back as
`{"success": False, "error": "..."}` so the LLM layer can read the failure and
explain it to the user instead of crashing.

## Demo video

[Watch the demo](https://drive.google.com/file/d/1cGRMmbJ4roZY1kwW4B1QFP2z3WANGy3r/view?usp=drive_link)

A screen recording showing:

1. Running `python llm_file_assistant.py "Read all resumes in the resumes folder"`
   and pointing out the `[tool call]` / `[tool result]` lines.
2. Running the "Find resumes mentioning Python experience" query.
3. Running the "Create a summary file for resume_john_doe.txt" query, then
   opening the generated summary file to show the result.
