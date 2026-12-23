"""Quick connectivity test for the Groq API using project root `.env`."""

from __future__ import annotations

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("LLM_API_KEY")
model = os.getenv("LLM_MODEL")

if not api_key:
    raise RuntimeError("LLM_API_KEY is missing in .env")
if not model:
    raise RuntimeError("LLM_MODEL is missing in .env")

client = Groq(api_key=api_key)

response = client.chat.completions.create(
    model=model,
    messages=[
        {
            "role": "user",
            "content": "Reply with Groq API connected successfully.",
        }
    ],
)

print(response.choices[0].message.content)
