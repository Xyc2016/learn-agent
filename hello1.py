import json
import os
import subprocess
import time

import requests
from dotenv import load_dotenv
from openai import OpenAI

raw_print = print
from rich import print
from rich.text import Text

load_dotenv(override=True)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

TEST_INPUTS = [
    "Check pwd",
    "Write a script hello_world.py, let it prints hello world, then run it",
    # "Who are you? In detail, please.",
    # "Write a 500-word history of Python in English.",
    # "What is my horoscope? I am an Aquarius.",
    # "I am tom.",
    # "Who am I?",
]


def get_horoscope(sign: str):
    return f"{sign}: Next Tuesday you will befriend a baby otter."


BASH_TOOL = {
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

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")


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


tools = [BASH_TOOL]


tool_map = {"bash": bash}


def main():
    inputs = []
    index = 0
    while True:
        print("[bold green]> [/bold green]", end="")
        if index < len(TEST_INPUTS):
            print(TEST_INPUTS[index])
        cur_input = input() if index >= len(TEST_INPUTS) else TEST_INPUTS[index]
        if cur_input.lower() in ["exit", "quit"]:
            break
        inputs.append(
            {
                "role": "user",
                "content": cur_input,
            }
        )
        index += 1

        while True:
            with client.responses.stream(
                model="deepseek-flash",
                input=inputs,
                reasoning={"effort": "none"},
                tools=tools,
            ) as stream:
                for ev in stream:
                    if ev.type == "response.output_text.delta":
                        raw_print(ev.delta, end="", flush=True)

                print()
                res = stream.get_final_response()

            inputs.extend(res.output)

            fn_calls = [item for item in res.output if item.type == "function_call"]
            if not fn_calls:
                break

            for item in fn_calls:
                if item.name not in tool_map:
                    result = f"TOOL {item.name} not exists"
                else:
                    fn = tool_map[item.name]
                    try:
                        result = fn(
                            **json.loads(item.arguments),
                        )
                        if not isinstance(result, str):
                            result = json.dumps(result)
                    except Exception as e:
                        result = f"TOOL {item.name} EXECUTION FAILED: {str(e)[:100]}"
                print(
                    Text.assemble(
                        (f"Tool {item.name} called with result: ", "bold yellow"),
                        str(result),
                    )
                )
                inputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": result,
                    }
                )


if __name__ == "__main__":
    main()
