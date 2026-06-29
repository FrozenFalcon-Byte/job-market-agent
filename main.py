"""
Job Market Intelligence Agent
Usage: python main.py "your question here"
"""

import sys
import re
import webbrowser
from langchain_core.messages import HumanMessage, AIMessage

from agent.graph import build_graph


def extract_chart_paths(text: str) -> list[str]:
    return re.findall(r'/[^\s]+\.html', text)


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py \"your question here\"")
        print("\nExample questions:")
        print('  python main.py "What Python skills are trending in ML jobs?"')
        print('  python main.py "Average salary for senior ML engineers?"')
        print('  python main.py "How has demand for Rust changed recently?"')
        sys.exit(0)

    question = " ".join(sys.argv[1:])
    graph = build_graph()

    print(f"\n{'='*60}")
    print(f"Question: {question}")
    print(f"{'='*60}\n")

    chart_paths = []

    for chunk in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode="values",
        config={"recursion_limit": 15},
    ):
        last_msg = chunk["messages"][-1]

        # Show tool calls as they happen
        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
            for tc in last_msg.tool_calls:
                print(f"\033[33m[→ Using tool: {tc['name']}]\033[0m")

        # Print tool results briefly
        elif hasattr(last_msg, "type") and last_msg.type == "tool":
            content = str(last_msg.content)
            preview = content[:200] + "..." if len(content) > 200 else content
            print(f"\033[90m[Tool result preview: {preview}]\033[0m\n")
            paths = extract_chart_paths(content)
            chart_paths.extend(paths)

        # Print final AI answer
        elif isinstance(last_msg, AIMessage) and not getattr(last_msg, "tool_calls", None):
            print("\n\033[1mAnswer:\033[0m")
            print(last_msg.content)
            paths = extract_chart_paths(last_msg.content)
            chart_paths.extend(paths)

    if chart_paths:
        print(f"\n\033[32m[Chart(s) generated and opened in browser]\033[0m")


if __name__ == "__main__":
    main()
