def run():
    import os
    from dotenv import load_dotenv

    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.tools import tool
    from langchain.agents import create_agent

    load_dotenv()

    gemini_api_key = os.getenv("GEMINI_API_KEY")

    @tool("task-tool")
    def add_task():
        """
        Add a new task for user's task list.
        Use this when user wants to add or update list.
        """
        print("I'm adding a task")
        return "Task tool executed"

    @tool("call-tool")
    def call_someone():
        """
        Call a contact from user's contact list.
        Use this when user wants to call someone.
        """
        print("I am calling someone")
        return "Call tool executed"

    tools = [add_task, call_someone]

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
    )

    input_from_user = "Call my mom"

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="You are a helpful AI bot. Your name is Bob."
    )

    response = agent.invoke({
        "messages": [
            {"role": "user", "content": input_from_user}
        ]
    })

    print(response["messages"][-1].content)