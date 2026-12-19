import os

import requests
from dotenv import load_dotenv
import json
from rich import print
load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
import time

def main():
    with requests.post(
        "https://api.deepseek.com/responses",
        headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": "deepseek-flash",
            "input": "What is the capital of France? Explain in detail.",
            "reasoning": {"effort": "none"},
            "stream": True,
        },
        stream=True,
        timeout=30,
    ) as r:
        r.raise_for_status()

        for raw_line in r.iter_lines():
            line = raw_line.decode("utf-8")
            if line:
                # print(line)
                # if line.startswith("event:"):
                #     ev = line.split("event:")[1].strip()
                #     print(ev)
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                    data = json.loads(data_str)
                    if data["type"] == "response.output_text.delta":
                        content = data["delta"]
                        print(content, end="", flush=True)
                        # time.sleep(0.01)
                    else:
                        print("DEBUG: ", data["type"])





if __name__ == "__main__":
    main()
