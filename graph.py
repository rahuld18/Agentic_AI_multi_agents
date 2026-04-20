"""
Graph Construction Module

This file is responsible for wiring up our Multi-Agent team using LangGraph.
Think of LangGraph as a workflow engine that connects our individual Python functions (nodes)
into a directed graph, where edges represent the flow of data or execution.
"""

# IMPORT EXPLANATION:
# langgraph.graph: The core module for building graphs.
# StateGraph: A graph that passes a state object between its nodes.
# END: A special node representing the end of the graph's execution.
from langgraph.graph import StateGraph, END

# IMPORT EXPLANATION:
# We import our custom TeamState schema and the agent nodes we defined in the 'team' package.
from team.state import TeamState
from team.nodes import ceo_node, researcher_node, engineer_node, reviewer_node

# ==========================================
# 1. Initialize Graph with our Custom State
# ==========================================
# We create a StateGraph and pass it our TeamState type.
# This tells LangGraph exactly what the 'state' dictionary looks like as it moves from node to node.
builder = StateGraph(TeamState)

# ==========================================
# 2. Add all Nodes to the Graph
# ==========================================
# A 'node' is simply a step in the process. We bind a string name (like "CEO") 
# to the actual Python function (like ceo_node).
builder.add_node("CEO", ceo_node)
builder.add_node("Researcher", researcher_node)
builder.add_node("Engineer", engineer_node)
builder.add_node("Reviewer", reviewer_node)

# ==========================================
# 3. Define the Entry Point
# ==========================================
# The graph needs to know where to begin execution.
# We set the CEO as the entry point because the CEO is responsible for analyzing
# the initial user request and delegating the task.
builder.set_entry_point("CEO")

# ==========================================
# 4. Define the Central Hub (CEO) Routing
# ==========================================
# In our architecture, the CEO acts as a central dispatcher.
# After the CEO executes, we must decide where to go next based on what the CEO decided.

def router(state: TeamState):
    """
    This is a routing function (or conditional edge function).
    It reads the current state and returns the strict string name of the next node.
    """
    # We fetch the `next_agent` field that the CEO node intentionally set in the state.
    # If it's missing somehow, we default to "FINISH".
    next_node = state.get("next_agent", "FINISH")
    
    # If the CEO decided we are done, we route to LangGraph's special END node.
    if next_node == "FINISH":
        return END
        
    return next_node

# We add a conditional edge starting from the "CEO" node. 
# LangGraph will call the `router` function, and based on its string output, 
# it will follow the path defined in the dictionary below.
builder.add_conditional_edges(
    "CEO", 
    router,
    # This dictionary maps the string returned by our router function
    # to the actual name of the node in the graph.
    {"Researcher": "Researcher", "Engineer": "Engineer", "Reviewer": "Reviewer", END: END}
)

# ==========================================
# 5. Define Worker Edges
# ==========================================
# We define standard (unconditional) edges for out workers.
# Whenever a worker (Researcher, Engineer, Reviewer) finishes their job, 
# they ALWAYS return control back to the CEO.
# This creates a "hub-and-spoke" architecture where the CEO is the hub.
builder.add_edge("Researcher", "CEO")
builder.add_edge("Engineer", "CEO")
builder.add_edge("Reviewer", "CEO")

# ==========================================
# 6. Compile the Graph
# ==========================================
# Compiling verifies the graph structure, ensures there are no dead-ends,
# and prepares the application to be executed (`run` or `stream`).
team_graph = builder.compile()
