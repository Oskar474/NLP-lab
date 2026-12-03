# Zadanie 3
# Utwórz agenta z dwoma narzędziami dostępnymi:
# - ładowarką pdfów
# - narzędzie do streszcznia tekstów (tu moze być inny llm, dowolnie)
# Agent dostaje pdf (przykłąd w folderze: example.pdf) i zwraca streszczoną wersję użytkownikowi
from colorama import Fore, init


def run():
    import os
    from pathlib import Path
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_community.document_loaders import PyPDFLoader
    from langchain.tools import tool
    from langchain.agents import create_agent

    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    init(autoreset=True)

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
    )

    @tool("pdf-loader")
    def load_pdf(filename: str) -> str:
        """
        Load a PDF file and return its text.
        Use this tool when the user wants to read a PDF.
        """
        print(f"Loading PDF: {filename}")

        path = Path(__file__).parent / filename
        loader = PyPDFLoader(str(path))
        pages = loader.load()

        return "\n".join(page.page_content for page in pages)

    @tool("text-summarizer", return_direct=True)
    def summarize_text(text: str) -> str:
        """
        Summarize the provided text.
        Use this tool when the user wants a summary.
        """
        print("Summarizing text...")

        response = llm.invoke(
            f"Summarize the following text:\n{text}"
        )

        return response.text

    tools = [load_pdf, summarize_text]

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are a helpful AI bot. "
            "When asked to summarize a PDF, first use the "
            "pdf-loader tool, then pass the extracted text "
            "to the text-summarizer tool. "
            "Return the resulting summary to the user."
        )
    )

    user_request = "Please load and summarize the PDF file: example.pdf"

    print(Fore.GREEN + user_request + "\n")

    response = agent.invoke({
        "messages": [
            {"role": "user", "content": user_request}
        ]
    })

    print(response["messages"][-1].text.replace("\n\n","\n"))