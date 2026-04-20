"""
Search Tool Module

This module defines a custom web search tool that can be used by an AI agent (specifically the Researcher node)
to look up real-time information on the internet.
"""

# IMPORT EXPLANATION:
# duckduckgo_search: A library that allows us to perform web searches using DuckDuckGo.
# We use this because it's free and doesn't require an API key to run.
# DDGS is the main class used to execute the search queries.
from duckduckgo_search import DDGS

# IMPORT EXPLANATION:
# langchain_core.tools: LangChain is a framework for developing applications powered by language models.
# The 'tool' decorator converts a standard Python function into a tool that an AI agent can understand and execute.
from langchain_core.tools import tool

# NOTE: We create a custom tool using the duckduckgo_search library directly
# rather than using LangChain's built-in wrapper. This gives us more control 
# over the search process and helps avoid version/dependency conflicts.

@tool
def duckduckgo_search(query: str) -> str:
    """
    A web search tool. Use it to search for recent information, code documentation, or facts.
    
    The docstring you see here is actually VERY important in LangChain. The AI agent reads this 
    docstring to understand *when* and *why* it should use this specific tool.
    
    Args:
        query (str): The search query to look up.
        
    Returns:
        str: A stringified list of search results or an error message.
    """
    try:
        # We use a 'with' statement for DDGS(). This ensures that the network connection 
        # is properly closed and resources are cleaned up after the search is complete.
        with DDGS() as ddgs:
            # We fetch up to 3 search results using the text() method.
            # Using a list comprehension, we gather the results into a Python list.
            results = [r for r in ddgs.text(query, max_results=3)]
            
            # Since the AI model expects string inputs/outputs generally, we cast the 
            # list of dictionaries into a single string to return.
            return str(results)
            
    except Exception as e:
        # Error handling is crucial when dealing with external networks. 
        # If the search fails (e.g., due to no internet, rate limits), we return a graceful 
        # error message instead of crashing the entire script. The AI can read this error
        # and potentially try a different approach.
        return f"Search failed: {str(e)}"

# EXPOTING THE TOOLS:
# We place our tool function into a list. This makes it easy to import this list 
# into other files (like our agent initialization file) and pass an array of tools 
# directly to the LLM.
tools = [duckduckgo_search]
