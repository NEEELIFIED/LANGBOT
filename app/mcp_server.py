"""MCP server with the chatbot's tools: web search, a calculator, stock prices,
and search over the user's uploaded documents (RAG, see rag_store.py).

The chatbot backend starts this file as a background process and talks to it
over stdio using the Model Context Protocol (MCP). Any other MCP client, such
as Claude Desktop, Cursor or VS Code, can use the same tools.

Try it on its own in the MCP Inspector (needs Node.js and the CLI extra):
    pip install "mcp[cli]"
    mcp dev app/mcp_server.py
"""

from __future__ import annotations

import ast
import contextlib
import math
import operator
import sys
from typing import Any

# Import these at startup, not inside the tools. On Windows, importing yfinance
# while the server is waiting to read stdin hangs forever.
import yfinance as yf
from ddgs import DDGS
from mcp.server.fastmcp import FastMCP

import rag_store

mcp = FastMCP("chatbot-tools")


# Over stdio, stdout carries the MCP messages, so a stray print() from a
# library (yfinance prints some errors) would corrupt them. Send it to stderr.
def _quiet() -> contextlib.AbstractContextManager[Any]:
    return contextlib.redirect_stdout(sys.stderr)


@mcp.tool()
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo.

    Use for current events, recent facts, or anything you are unsure about.
    Returns the top results as a numbered list with titles, links and snippets.
    """
    with _quiet():
        results = DDGS().text(query, max_results=5)
    if not results:
        return f"No results found for {query!r}."
    return "\n\n".join(
        f"{i}. [{r.get('title', 'Untitled')}]({r.get('href', '')})\n{r.get('body', '')}"
        for i, r in enumerate(results, 1)
    )


# ---------- Calculator ----------
# Evaluates arithmetic safely by walking the parsed expression, instead of
# calling eval(), which would run any Python code the model sends.

_OPERATORS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCTIONS = {
    name: getattr(math, name)
    for name in (
        "sqrt", "cbrt", "exp", "log", "log10", "log2", "sin", "cos", "tan",
        "asin", "acos", "atan", "sinh", "cosh", "tanh", "radians", "degrees",
        "factorial", "floor", "ceil", "gcd", "lcm", "comb", "perm",
    )
} | {"abs": abs, "round": round, "min": min, "max": max}
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _evaluate(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and not node.keywords
    ):
        return _FUNCTIONS[node.func.id](*(_evaluate(arg) for arg in node.args))
    raise ValueError(f"Unsupported expression: {ast.unparse(node)}")


@mcp.tool()
def calculator(expression: str) -> str:
    """Evaluate a math expression exactly. Use for any arithmetic.

    Supports + - * / // % ** and parentheses, the constants pi, e and tau, and
    functions such as sqrt, log, log10, sin, cos, tan, factorial, round, abs,
    min and max. Write percentages as decimals: 15% of 80 is "0.15 * 80".
    """
    try:
        result = _evaluate(ast.parse(expression.replace("^", "**"), mode="eval"))
    except ZeroDivisionError:
        return "Error: division by zero."
    except (ValueError, TypeError, SyntaxError, OverflowError) as exc:
        return f"Error: {exc}"
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        result = int(result)
    return f"{expression} = {result}"


@mcp.tool()
def get_stock_price(symbol: str) -> str:
    """Get the latest stock price for a ticker symbol, such as AAPL or MSFT.

    Use the exchange suffix for non-US stocks, for example RELIANCE.NS or
    TCS.NS for India (NSE) and 7203.T for Tokyo. Returns the price, the change
    since the previous close, and the currency. Prices may be delayed.
    """
    symbol = symbol.strip().upper()
    not_found = f"Could not find a price for {symbol!r}. Check the ticker symbol."
    with _quiet():
        try:
            info = yf.Ticker(symbol).fast_info
            price = info["lastPrice"]
            previous = info["previousClose"]
            currency = info["currency"]
        except Exception:
            return not_found
    if price is None or (isinstance(price, float) and math.isnan(price)):
        return not_found
    change = price - previous
    percent = change / previous * 100 if previous else 0.0
    return (
        f"{symbol}: {price:,.2f} {currency} "
        f"({change:+,.2f}, {percent:+.2f}% since the previous close)"
    )


# ---------- Documents (RAG) ----------


@mcp.tool()
def search_documents(query: str, k: int = 5) -> str:
    """Search the user's uploaded documents (PDFs and text files) by meaning.

    Use whenever the user asks about their documents, files or PDFs, or about
    a topic their documents may cover. Write the query as a short description
    of the information you need. Returns the k most relevant passages
    (default 5, at most 20), each with its file name and page number.
    """
    k = max(1, min(int(k), 20))
    result = rag_store.search(query, k)
    if not result.hits:
        return (
            "The document library is empty. Ask the user to attach a PDF or "
            "text file with the paperclip in the message box."
        )
    passages = "\n\n".join(
        f"[{i}] {hit.document}"
        + (f", page {hit.page}" if hit.page else "")
        + f" (similarity {hit.score:.2f})\n{hit.text}"
        for i, hit in enumerate(result.hits, 1)
    )
    return (
        f"{passages}\n\n"
        f"Searched {result.total_chunks:,} chunks with FAISS {rag_store.INDEX_TYPE} "
        f"in {result.search_ms:.2f} ms (embedding the query took {result.embed_ms:.0f} ms)."
    )


@mcp.tool()
def list_documents() -> str:
    """List the documents in the user's library, with page and chunk counts.

    Use when the user asks which documents or files they have uploaded.
    """
    documents = rag_store.list_documents()
    if not documents:
        return "The document library is empty."
    return "\n".join(
        f"- {doc.name}: "
        + (f"{doc.pages} pages, " if doc.pages else "")
        + f"{doc.chunks} chunks, added {doc.added_at.replace('T', ' ')}"
        for doc in documents
    )


if __name__ == "__main__":
    mcp.run()  # stdio transport
