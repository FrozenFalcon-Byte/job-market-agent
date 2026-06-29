from langchain_core.tools import tool


@tool
def web_search(query: str) -> str:
    """Search the live internet for current job market news, trends, and salary data.
    Use for questions about recent developments, 2025 trends, or events after the dataset's 2023-2024 window."""
    try:
        from ddgs import DDGS
    except ImportError:
        return "ERROR: ddgs not installed. Run: pip install ddgs"

    try:
        results = list(DDGS().text(query, max_results=5))
    except Exception as e:
        return f"Web search failed: {e}"

    if not results:
        return "No web results found."

    lines = [f"Web search results for: '{query}'\n"]
    for i, r in enumerate(results, 1):
        title = r.get("title", "No title")
        body = r.get("body", "")[:300]
        href = r.get("href", "")
        lines.append(f"{i}. **{title}**\n   {body}...\n   Source: {href}\n")

    return "\n".join(lines)
