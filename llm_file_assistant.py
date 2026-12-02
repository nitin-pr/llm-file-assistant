"""LLM-powered assistant that uses fs_tools via Gemini (Google AI) function calling.

Usage:
    python llm_file_assistant.py                      # interactive chat
    python llm_file_assistant.py "your question here" # single query, then exit

Requires the GEMINI_API_KEY environment variable to be set. Get a key at
https://aistudio.google.com/apikey
"""

from __future__ import annotations

import json
import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types

import fs_tools

load_dotenv()

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

TOOLS = [
    types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="read_file",
                description=(
                    "Read a resume file (.pdf, .txt, or .docx) and return its "
                    "extracted text content plus metadata (size, modified date, "
                    "word count)."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "filepath": types.Schema(
                            type=types.Type.STRING,
                            description="Path to the file to read.",
                        ),
                    },
                    required=["filepath"],
                ),
            ),
            types.FunctionDeclaration(
                name="list_files",
                description=(
                    "List files in a directory, optionally filtered by extension "
                    "(e.g. '.pdf', '.txt', '.docx')."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "directory": types.Schema(
                            type=types.Type.STRING,
                            description="Directory to list files from.",
                        ),
                        "extension": types.Schema(
                            type=types.Type.STRING,
                            description="Optional extension filter, e.g. '.pdf' or '.txt'.",
                        ),
                    },
                    required=["directory"],
                ),
            ),
            types.FunctionDeclaration(
                name="write_file",
                description="Write text content to a file, creating parent directories if they don't exist.",
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "filepath": types.Schema(
                            type=types.Type.STRING,
                            description="Destination file path.",
                        ),
                        "content": types.Schema(
                            type=types.Type.STRING,
                            description="Text content to write.",
                        ),
                    },
                    required=["filepath", "content"],
                ),
            ),
            types.FunctionDeclaration(
                name="search_in_file",
                description=(
                    "Case-insensitively search a single file's content for a "
                    "keyword and return each match with surrounding context."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "filepath": types.Schema(
                            type=types.Type.STRING,
                            description="File to search.",
                        ),
                        "keyword": types.Schema(
                            type=types.Type.STRING,
                            description="Keyword or phrase to search for.",
                        ),
                    },
                    required=["filepath", "keyword"],
                ),
            ),
        ]
    )
]

TOOL_FUNCTIONS = {
    "read_file": fs_tools.read_file,
    "list_files": fs_tools.list_files,
    "write_file": fs_tools.write_file,
    "search_in_file": fs_tools.search_in_file,
}

SYSTEM_PROMPT = (
    "You are a file assistant that ONLY helps users work with resume/file-system "
    "operations using the provided tools (read_file, list_files, write_file, "
    "search_in_file). Always call a tool to inspect real files rather than "
    "guessing their contents. To search across many resumes, first call "
    "list_files to discover candidate files, then call search_in_file or "
    "read_file on each relevant one. When asked to create a summary file, read "
    "the source file first, then write the summary with write_file.\n\n"
    "If a user query is not about reading, listing, writing, or searching files "
    "(e.g. general knowledge, trivia, coding help unrelated to this project, "
    "small talk), do NOT answer it from your own knowledge. Politely decline and "
    "explain that you can only help with file/resume operations in this "
    "directory, giving one or two example queries you can handle instead."
)


def run_tool(name: str, args: dict):
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return {"success": False, "error": f"Unknown tool: {name}"}
    try:
        return func(**args)
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def ask(client: "genai.Client", contents: list, verbose: bool = True) -> str:
    """Send contents to Gemini, executing any tool calls until a final text reply."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    while True:
        response = client.models.generate_content(model=MODEL, contents=contents, config=config)
        candidate = response.candidates[0]
        contents.append(candidate.content)

        function_calls = [part.function_call for part in candidate.content.parts if part.function_call]

        if not function_calls:
            return response.text or ""

        response_parts = []
        for fc in function_calls:
            if verbose:
                print(f"  [tool call] {fc.name}({json.dumps(dict(fc.args))})")
            result = run_tool(fc.name, dict(fc.args))
            if verbose:
                preview = json.dumps(result, default=str)
                if len(preview) > 300:
                    preview = preview[:300] + "...}"
                print(f"  [tool result] {preview}")
            response_parts.append(types.Part.from_function_response(name=fc.name, response={"result": result}))

        contents.append(types.Content(role="user", parts=response_parts))


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Error: set the GEMINI_API_KEY environment variable before running.", file=sys.stderr)
        sys.exit(1)

    client = genai.Client(api_key=api_key)
    contents: list = []

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(f"you> {query}\n")
        contents.append(types.Content(role="user", parts=[types.Part(text=query)]))
        answer = ask(client, contents)
        print(f"\nassistant> {answer}")
        return

    print("LLM File Assistant - ask about files in ./resumes (type 'exit' to quit)\n")
    while True:
        try:
            query = input("you> ").strip()
        except EOFError:
            break
        if not query or query.lower() in {"exit", "quit"}:
            break

        contents.append(types.Content(role="user", parts=[types.Part(text=query)]))
        answer = ask(client, contents)
        print(f"\nassistant> {answer}\n")


if __name__ == "__main__":
    main()
