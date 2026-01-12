import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import ToolMessage

load_dotenv()

SERVERS = {
    "MCP-MATH-SERVER": {
      "command": "C:\\Users\\singh\\AppData\\Local\\Programs\\Python\\Python311\\Scripts\\uv.exe",
      "args": [
        "run",
        "--with",
        "fastmcp",
        "fastmcp",
        "run",
        "E:\\Learning-2026\\MCP\\SERVERS\\mcp-math-server\\main.py"
      ],
      "env": {
        "PATH": "C:\\Program Files\\nodejs"
      },
      "transport": "stdio",
    },

    "expense-mcp-server": {
    "transport": "streamable_http", # if failure try sse
    "url": "https://harsh-singh-test-server.fastmcp.app/mcp"
    },

    "manim-server": {
        "command": "C:\\Users\\singh\\AppData\\Local\\Programs\\Python\\Python311\\python.exe",
        "args": [
            "C:\\Users\\singh\\OneDrive\\Desktop\\manim-mcp-server\\src\\manim_server.py"
        ],
        "env": {
            "MANIM_EXECUTABLE": "C:\\Users\\singh\\AppData\\Local\\Programs\\Python\\Python311\\Scripts\\manim.exe"
        },
        "transport": "stdio",
    }

    }

async def main():
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()

    named_tools = {}
    for tool in tools:
        named_tools[tool.name] = tool

    print(f"Tools available: {named_tools.keys()}")

    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    # prompt = "What is the product of 12 and 15?"
    # prompt = "What is the capital of India?"
    # prompt = "Add an Expense for 4th Jan for Groceries for 20 Rs"
    prompt = "Create a manim animation for a rotating square. use manim tool"
    response = await llm_with_tools.ainvoke(prompt)

    if not getattr(response, "tool_calls", None):
        print("\nLLm Reply:", response.content)
        return

    tool_messages = []
    for tc in response.tool_calls:
        selected_tool = tc["name"]
        selected_tool_args = tc.get("args") or {}
        selected_tool_id = tc["id"]

        # print(f"Selected tool: {selected_tool} with args: {selected_tool_args}")

        tool_result = await named_tools[selected_tool].ainvoke(selected_tool_args)
        # print(f"Tool Result: {tool_result}")
        tool_messages.append(ToolMessage(content=tool_result, tool_call_id=selected_tool_id))

    final_response = await llm_with_tools.ainvoke([prompt, response, *tool_messages])
    print(f"Final response: {final_response.content}")

if __name__ == "__main__":
    asyncio.run(main())
