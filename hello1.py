import json
import os
import time
from openai import OpenAI
import requests
from dotenv import load_dotenv
from rich import print

load_dotenv(override=True)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

TEST_INPUTS = [
    "Who are you?",
    # "Write a 500-word history of Python in English.",
    "I am tom.",
]


client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")


def main():
    res = client.responses.create(
        model="deepseek-flash",
        input=TEST_INPUTS[0],
        reasoning={"effort": "none"},
    )
    print(res.output[0].content[0].text)


if __name__ == "__main__":
    main()