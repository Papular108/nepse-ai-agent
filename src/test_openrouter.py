import os
from dotenv import load_dotenv
from openai import OpenAI
from rich import print as rprint
from rich.panel import Panel

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)

rprint("[yellow]Calling free model via OpenRouter...[/yellow]\n")

response = client.chat.completions.create(
    model="openrouter/free",
    messages=[
        {
            "role": "user",
            "content": "I am from Nepal learning to build AI agents. Say hello and give me one short piece of advice."
        }
    ],
    max_tokens=300
)

reply = response.choices[0].message.content
model_used = response.model
rprint(Panel(reply, title=f"Response from {model_used}", border_style="green"))
