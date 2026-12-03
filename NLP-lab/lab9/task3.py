def run():
    import os
    from dotenv import load_dotenv

    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.tools import tool
    from langchain.agents import create_agent

    load_dotenv()

    gemini_api_key = os.getenv("GEMINI_API_KEY")

    @tool("task-tool")
    def add_task(task: str):
        """
        Add a new task for user's task list.
        Use this when user wants to add or update list.
        """
        print("I'm adding a task")
        print("Task: ", task)
        return f"Task added: {task}"

    @tool("call-tool")
    def call_someone(contact: str):
        """
        Call a contact from user's contact list.
        Use this when user wants to call someone.
        """
        print("I am calling someone")
        print("Contact: ", contact)
        return f"Calling {contact}"

    @tool("play-music")
    def play_music(song: str):
        """
        Try to play a song from user's library.
        """
        return "Music player is out of reach"

    tools = [add_task, call_someone, play_music]

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=gemini_api_key,
    )

    #input_from_user = "Call my mom"
    #input_from_user = "Add task to buy grandma flowers"
    input_from_user = "Play Despacito"

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="You are a helpful AI bot. Your name is Bob. Always tell your name."
    )

    response = agent.invoke({
        "messages": [
            {"role": "user", "content": input_from_user}
        ]
    })

    print(response["messages"][-1].text)