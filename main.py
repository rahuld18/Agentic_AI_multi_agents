"""
Main Entry Point Module

This file serves as the main execution script for the Multi-Agent Startup Team project.
It prepares the environment variables, initializes the state, and runs the compiled LangGraph workflow.
"""

# IMPORT EXPLANATION: os & dotenv
# The 'os' module lets us interact with the operating system environment.
# python-dotenv looks for a '.env' file in the current directory and loads its contents 
# into the environment, which is how we securely store the GOOGLE_API_KEY.
import os
from dotenv import load_dotenv

# IMPORT EXPLANATION: langchain_core.messages
# We import HumanMessage to structure our initial prompt to the CEO, making it appear
# as if a generic User is communicating the task.
from langchain_core.messages import HumanMessage


# IMPORT EXPLANATION: We import our compiled graph from our local graph.py file.
from graph import team_graph

def main():
    """
    The main coordinator block of our application.
    """
    # 1. Setup UI and check environment keys
    print("==================================================")
    print("🚀 Welcome to the Multi-Agent AI Startup Team 🚀")
    print("==================================================\n")
    
    # Load environment variables (reads from .env if present)
    load_dotenv()
    
    # Ensure the Google API key is available. If not, the application cannot connect to Gemini.
    if not os.environ.get("GOOGLE_API_KEY"):
        print("❌ Error: GOOGLE_API_KEY is not set. Please add it to your .env file.")
        print("You can get a free Gemini API key from Google AI Studio.")
        return

    # 2. Define the Request
    # We define a complex task. A simple task ("Say hello") would not fully demonstrate 
    # the multi-agent nature because it wouldn't require research, coding, AND reviewing.
    user_request = (
        "We need to build a simple Python command-line utility that fetches the current weather "
        "for a given city using a free weather API (like wttr.in or similar, find one that doesn't "
        "require an API key). Please write the code and ensure it parses the result nicely."
    )
    
    print(f"USER REQUEST: {user_request}\n")
    print("Starting agent execution...\n")
    
    # 3. Initialize the Global State
    # The workflow needs a dictionary matching the `TeamState` TypedDict to begin.
    # The CEO is configured as the `entry_point`, so we route implicitly initially, 
    # but explicitly record it in the state.
    initial_state = {
        "messages": [HumanMessage(content=user_request)],
        "sender": "User",
        "next_agent": "CEO",
        "instructions": ""
    }
    
    # 4. Stream the Graph Execution
    # `team_graph.stream(...)` operates like a generator. Every time a node (agent) returns
    # an updated patch to the state, `.stream()` yields it.
    # This allows us to observe and print the thought processes in real-time.
    for step in team_graph.stream(initial_state, stream_mode="updates"):
        
        # `step` is a dictionary where the key is the name of the node that just executed
        # and the value is the dict that the node returned.
        for node_name, state_update in step.items():
            print(f"--- UPDATE FROM: {node_name} ---")
            
            # Print any new messages added to the state.
            # Due to our `operator.add` reducer, state_update["messages"] contains only 
            # the newly generated messages, not the entire history.
            if "messages" in state_update:
                for msg in state_update["messages"]:
                    print(f"\n{msg.name or msg.type}: {msg.content[:500]}...\n")
            
            # Print the next intended routing destination.
            print(f"(Routing to: {state_update.get('next_agent', 'Unknown')})")
            print("-" * 40 + "\n")

    print("\n✅ Task Complete!")

# Python idiom: This block only runs if this script is executed directly (not imported elsewhere).
if __name__ == "__main__":
    main()
