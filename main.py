import os

import requests
from dotenv import load_dotenv
from rich import print
import json
load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")


def main():
    inputs = []
    while True:
        print("[bold yellow]>[/bold yellow]", end=" ")
        question = input()
        if question.lower() in ["exit", "quit"]:
            break
        inputs.append({"role": "user", "content": question})
        with requests.post(
            "https://api.deepseek.com/responses",
            headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}", "Content-Type": "application/json"},
            json={
                "model": "deepseek-flash",
                "input": inputs,
                "reasoning": {"effort": "none"},
                "stream": True,
            },
            timeout=30,
            stream=True
        ) as r:
            r.raise_for_status()
            print("[bold blue]Answer:[/bold blue]: ", end="")

            for raw_line in r.iter_lines():
                line = raw_line.decode("utf-8")
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    data = json.loads(data_str)
                    if data["type"] == "response.output_text.delta":
                        content = data["delta"]
                        print(content, end="", flush=True)
                    elif data["type"] == "response.completed":
                        print()
                        inputs.append({"role": "assistant", "content": data["response"]["output"][0]["content"][0]["text"]})
                        break



if __name__ == "__main__":
    main()
