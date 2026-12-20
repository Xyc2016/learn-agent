import json
import os
import time

import requests
from dotenv import load_dotenv
from openai import OpenAI
from rich import print

load_dotenv(override=True)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

TEST_INPUTS = [
    "Who are you? In detail, please.",
    # "Write a 500-word history of Python in English.",
    # "What is my horoscope? I am an Aquarius.",
    "I am tom.",
    "Who am I?",
]


client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")
tools = [
    {
        "type": "function",
        "name": "get_horoscope",
        "strict": True,
        "description": "Get today's horoscope for an astrological sign.",
        "parameters": {
            "type": "object",
            "properties": {
                "sign": {
                    "type": "string",
                    "description": "An astrological sign like Taurus or Aquarius",
                },
            },
            "required": ["sign"],
            "additionalProperties": False,
        },
    },
]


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
        with client.responses.stream(
            model="deepseek-flash",
            input=inputs,
            reasoning={"effort": "none"},
            tools=tools,
        ) as stream:
            for ev in stream:
                if ev.type == "response.output_text.delta":
                    print(ev.delta, end="")

        print()
        res = stream.get_final_response()

        inputs.extend(res.output)


if __name__ == "__main__":
    main()
