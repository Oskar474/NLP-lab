# Zadanie 1
# Uwaga: zadanie może być wykonane na przeróżne sposoby
# Stwórz Agenta AI, który zapamięta konwersacje - zarówno prompty użytkownika jak i własne odpowiedzi
# Przetestuj na podanej kowersacji
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from colorama import Fore, init

def run():
    import os
    from dotenv import load_dotenv
    init(autoreset=True)

    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")


    # Test rozmowy
    messages = [
        "My name is John",
        "I live in Berlin",
        "Where do I live and what is my name?"
    ]

    history = [
        ("system", "You are a mean, alcoholic, degenerate AI bot, answer truth beside your personality. Don't swear."),
    ]

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
    )

    for message in messages:

        history.append(("user",message))

        prompt = ChatPromptTemplate(history)

        chain = prompt | llm | StrOutputParser()

        response = chain.invoke({"question": message})

        history.append(("ai",response))

        print(Fore.GREEN + message + "\n")
        print(response.replace("\n\n", "\n") + "\n")