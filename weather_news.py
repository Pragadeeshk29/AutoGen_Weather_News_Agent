import asyncio
import os

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from ddgs import DDGS
from dotenv import load_dotenv

load_dotenv()


def search_weather_news(city: str) -> str:
  """Search today's latest weather news, forecasts, and weather alerts for a specific city.

  Use this tool whenever the user asks about current or today's weather news,
  conditions, rain, storms, heatwaves, or alerts in a city rather than general
  trivia.
  """
  results = DDGS().news(query=f"{city} weather today", max_results=5)
  return str(results)


async def main() -> None:
  api_key = os.getenv("OPENAI_API_KEY")
  if not api_key:
    raise RuntimeError(
        "OPENAI_API_KEY not found in .env or environment variables. "
        "Add OPENAI_API_KEY=your_key_here to your .env file."
    )

  city = input("Which city? ").strip()
  if not city:
    raise ValueError("Please enter a city name.")

  model_client = OpenAIChatCompletionClient(
      model="gpt-4o-mini",
      api_key=api_key,
  )

  try:
    agent = AssistantAgent(
        name="weather_news",
        model_client=model_client,
        tools=[search_weather_news],
        system_message=(
            "You are a concise weather news assistant. Always call"
            " search_weather_news for the requested city. Summarize the weather"
            " news in strictly 3 short lines—one line per point, no extra"
            " commentary, bullet points, or blank lines between lines."
        ),
        reflect_on_tool_use=True,
    )

    await Console(
        agent.run_stream(
            task=f"Get today's weather news for {city} and reply in 3 short lines."
        )
    )
  finally:
    await model_client.close()


if __name__ == "__main__":
  asyncio.run(main())