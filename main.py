import os

import requests
from dotenv import load_dotenv
from rich import print
import json
import time
load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

TEST_INPUTS = [
    # "Who are you?",
    "Write a 500-word history of Python in English.",
    "I am tom.",
]

def main():
    inputs = []
    index = 0
    while True:
        print("[bold yellow]>[/bold yellow]", end=" ")
        question = TEST_INPUTS[index] if index < len(TEST_INPUTS) else input()
        index += 1
        if question.lower() in ["exit", "quit"]:
            break
        inputs.append({"role": "user", "content": question})
        start_time = time.perf_counter()
        ttft = None
        first_token_time = None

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
                        if ttft is None and data["delta"]:
                            first_token_time = time.perf_counter()
                            ttft = first_token_time - start_time

                        content = data["delta"]
                        print(content, end="", flush=True)
                    elif data["type"] == "response.completed":
                        end_time = time.perf_counter()
                        print()
                        # DEBUG
                        print(data)
                        decode_time = end_time - first_token_time if first_token_time else None
                        output_tokens = data["response"]["usage"]["output_tokens"]
                        tps = output_tokens / decode_time if decode_time is not None and decode_time > 0 else None
                        stats = {
                            "ttft": ttft,
                            "total_time": end_time - start_time,
                            "tps": tps,
                            "input_tokens": data["response"]["usage"]["input_tokens"],
                            "output_tokens": data["response"]["usage"]["output_tokens"],
                            "cached_tokens": data["response"]["usage"]["input_tokens_details"]["cached_tokens"],
                        }
                        print("\n[bold green]stats:[/bold green]", stats)
                        inputs.append({"role": "assistant", "content": data["response"]["output"][0]["content"][0]["text"]})
                        break



if __name__ == "__main__":
    main()
