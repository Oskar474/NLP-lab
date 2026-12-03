# Zadanie 2
# 1) Załaduj klucz Gemini API key
# 2) Stwórz funkcję wiki-search, która przyjmuje temat zapytania i zwraca krótki opis z wikipedii
# 3) Tworzymy Agenta LangChain sugerowany model="gemini-3.5-flash-lite"
# 4) Agent korzysta z narzędzia jeśli nie zna odpowiedzi
# 5) Agent zwraca odpwiedź
from tokenize import String

from colorama import Fore, init
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent

import os
import wikipedia
from dotenv import load_dotenv


def run():

    wikipedia.set_lang("en")
    wikipedia.set_user_agent("NLP-Lab/1.0 (twoj_email@example.com)")


    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    init(autoreset=True)

    user_inputs = [
        "Remind me to buy milk",
        "Tell me about Python programming",
        "Tell me about the Eiffel Tower"
    ]

    @tool("task-tool")
    def search_wiki(topic: str):
        """
        Search Wikipedia for information about a given topic.
        Use this tool when you do not know the answer
        or are uncertain about factual information.
        """
        print(f"Searching Wikipedia for: {topic}")
        result = wikipedia.summary(topic, sentences=5)

        print("---------")
        print("Wikipedia result:")
        print(result)
        print("---------")

        return result


    tools = [search_wiki]

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
    )

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="You are a helpful AI bot, answer short and precisely. Use tools when needed."
    )

    for user_input in user_inputs:

        print(Fore.GREEN + user_input + "\n")

        response = agent.invoke({
            "messages": [
                {"role": "user", "content": user_input}
            ]
        })

        print(response["messages"][-1].text.replace("\n\n", "\n") + "\n")
