"""
State Module

This module defines the 'shared memory' representing the state of the Multi-Agent system.
In LangGraph, state is passed from node to node (agent to agent). Rather than passing a single
string or message, we pass a dictionary whose schema is defined by a `TypedDict`.
"""

# IMPORT EXPLANATION: operator
# The operator module exports a set of efficient functions corresponding to the intrinsic operators of Python.
# We use `operator.add` to tell LangGraph how to append items to lists.
import operator

# IMPORT EXPLANATION: typing
# Typing utilities help define the strict structure of our State dictionary.
# TypedDict: Allows us to define dictionary types where the type of each value depends on its string key.
# Annotated: Used to decorate a type with context-specific metadata. In LangGraph, it's used to assign a reducer function.
# Sequence: Represents an ordered collection (like a List or Tuple).
from typing import TypedDict, Annotated, Sequence

# IMPORT EXPLANATION: langchain_core.messages
# BaseMessage is the parent class for all message types (HumanMessage, AIMessage, SystemMessage).
from langchain_core.messages import BaseMessage


class TeamState(TypedDict):
    """
    TeamState is the shared memory (State) for our LangGraph multi-agent system.
    Every single node (CEO, Researcher, Engineer, Reviewer) will read from this 
    state object to understand the history, and will return an updated version of this state.
    """
    
    # 1. MESSAGES 
    # This list keeps track of the entire conversation.
    # The `Annotated[..., operator.add]` part is critical in LangGraph. It is a "reducer".
    # It means: "When a node returns new messages, do NOT overwrite the existing messages list. 
    # Instead, ADD (append) the new messages to the existing list."
    messages: Annotated[Sequence[BaseMessage], operator.add]
    
    # 2. SENDER
    # We keep track of the string name of the agent who just finished speaking.
    # Since this does not have an `operator.add` reducer, returning {"sender": "CEO"}
    # will completely overwrite the previous value of `sender`.
    sender: str
    
    # 3. NEXT_AGENT
    # We maintain this state string to smoothly execute our conditional routing.
    # The CEO node explicitly sets this value (e.g., "Engineer" or "FINISH"). 
    # The router function in our graph then reads this value to route the flow.
    next_agent: str
    
    # 4. INSTRUCTIONS
    # We store the specific string instructions that the CEO generated for the next agent.
    # This explicit passing mechanism ensures that the next worker agent knows exactly
    # what they are responding to.
    instructions: str
