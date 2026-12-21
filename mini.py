import json
import os
import subprocess

import requests
from dotenv import load_dotenv

load_dotenv(override=True)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")


def bash(command: str) -> dict:
    print(f"RUNNING cmd {command}")
    result = subprocess.run(
        ["bash", "-c", command],
        capture_output=True,
        text=True,
        timeout=30,
    )

    return {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "exit_code": result.returncode,
    }


tools = [
    {
        "type": "function",
        "name": "bash",
        "description": (
            "Execute a Bash command and return its stdout, stderr and exit code. "
            "Use this tool to inspect files, create files, run scripts, "
            "and verify execution results. "
            "Each invocation runs in a new shell. "
            "Shell state does not persist between invocations."
        ),
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The Bash command to execute."}},
            "required": ["command"],
            "additionalProperties": False,
        },
        "strict": True,
    }
]

tool_map = {"bash": bash}


def main():
    inputs = []
    while True:
        print("> ", end="")
        cur_input = input()
        if cur_input.lower() == "exit":
            break
        inputs.append(
            {
                "role": "user",
                "content": cur_input,
            }
        )
        while True:
            resp = requests.post(
                "https://api.deepseek.com/responses",
                headers={
                    "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "deepseek-flash",
                    "input": inputs,
                    "reasoning": {"effort": "low"},
                    "instructions": "You are a coding agent.",
                },
            )

            print("1")
            resp.raise_for_status()
            data = resp.json()
            output = data["output"]
            for output_item in output:
                for content_item in output_item["content"]:
                    if content_item["type"] == "output_text":
                        print(content_item["text"])
            inputs.extend(output)

            fn_calls = [item for item in output if item["type"] == "function_call"]
            if not fn_calls:
                break

            for item in fn_calls:
                fn_name = item["name"]
                if fn_name not in tool_map:
                    result = f"TOOL {fn_name} not exists"
                else:
                    fn = tool_map[fn_name]
                    try:
                        result = fn(
                            **json.loads(item["arguments"]),
                        )
                        if not isinstance(result, str):
                            result = json.dumps(result)
                    except Exception as e:
                        result = f"TOOL {fn_name} EXECUTION FAILED: {str(e)[:100]}"
                print("DEBUG: ", f"Tool {fn_name} called with result: ")
                inputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": item["call_id"],
                        "output": result,
                    }
                )


if __name__ == "__main__":
    main()
