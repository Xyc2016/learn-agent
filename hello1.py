import json
import os
import subprocess
import time
from typing import Literal, TypedDict

import requests
from dotenv import load_dotenv
from openai import OpenAI

raw_print = print
from rich import print
from rich.text import Text

load_dotenv(override=True)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

TEST_INPUTS = [
    # "Check pwd",
    "在/Users/xyc/work/learn-agent/agent-playground下创建python项目，内容是一个flask server, 一个route，返回hello world, 端口5000。跑起来它"
    # "Write a script hello_world.py, let it prints hello world, then run it",
    # "Who are you? In detail, please.",
    # "Write a 500-word history of Python in English.",
    # "What is my horoscope? I am an Aquarius.",
    # "I am tom.",
    # "Who am I?",
]


class Todo(TypedDict):
    status: Literal["pending", "doing", "done"]
    content: str


STATE = {"todos": []}


def update_todos(todos: list[Todo]):
    STATE["todos"] = todos
    print("Updated todos", todos)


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


tools = [
    BASH_TOOL,
    {
        "type": "function",
        "name": "update_todos",
        "description": (
            "A tool updating todos for Plan and Execution in Coding Agent."
            "Update todos when you create a plan, or when you have new progress, or when you want to change you plan, or you just finished your plan. When you finished, set to []"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "description": "The full task list. Pass [] to clear it.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string", "enum": ["pending", "doing", "done"]},
                            "content": {"type": "string"},
                        },
                        "required": ["status", "content"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["todos"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


tool_map = {"bash": bash, "update_todos": update_todos}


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
                instructions="你是一个Coding Agent. 注意，你只能在/Users/xyc/work/learn-agent/agent-playground下读写文件，但是你可以使用全局的cli，例如python，uv。当你进行多步操作的时候，使用update_plan声明和更新你的计划",
                reasoning={"effort": "low"},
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
