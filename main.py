import os

import requests
from dotenv import load_dotenv
from rich import print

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
        r = requests.post(
            "https://api.deepseek.com/responses",
            headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}", "Content-Type": "application/json"},
            json={
                "model": "deepseek-flash",
                "input": inputs,
                "reasoning": {"effort": "none"},
            },
            timeout=30
        )
        r.raise_for_status()
        print("[bold blue]Answer:[/bold blue]: ", end="")


        inputs.append({"role": "assistant", "content": r.json()["output"][0]["content"][0]["text"]})
        answer = r.json()["output"][0]["content"]
        answer_text = answer[0]["text"]
        print(answer_text)



if __name__ == "__main__":
    main()
