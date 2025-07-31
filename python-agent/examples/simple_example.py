#!/usr/bin/env python3
"""Simple example showing basic agent usage."""

import asyncio
import os

from llm_agent import ReActAgent


async def simple_chat_example():
    """Simple chat example without tools."""
    # Get API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        return
    
    # Create agent without tools
    agent = ReActAgent(
        api_key=api_key,
        model="gpt-4",
        temperature=0.7
    )
    
    print("=== Simple Chat Example ===")
    
    # Single question
    question = "What is the capital of France?"
    print(f"Question: {question}")
    print("Answer: ", end="")
    
    async for response in agent.chat(question):
        if response.get("type") == "content":
            print(response.get("content", ""), end="", flush=True)
    
    print("\n")
    
    # Follow-up question
    followup = "What's the population of that city?"
    print(f"Follow-up: {followup}")
    print("Answer: ", end="")
    
    async for response in agent.chat(followup):
        if response.get("type") == "content":
            print(response.get("content", ""), end="", flush=True)
    
    print("\n")


async def complete_response_example():
    """Example using complete response instead of streaming."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        return
    
    agent = ReActAgent(
        api_key=api_key,
        model="gpt-4",
        stream_responses=False  # Disable streaming for complete response
    )
    
    print("=== Complete Response Example ===")
    
    question = "Explain the concept of machine learning in simple terms."
    print(f"Question: {question}")
    
    # Get complete response
    response = await agent.chat_complete(question)
    
    print("Complete Answer:")
    print(response["content"])
    print(f"\nMetadata: {response['metadata']}")


if __name__ == "__main__":
    print("Running simple examples...\n")
    
    # Run examples
    asyncio.run(simple_chat_example())
    print("\n" + "="*50 + "\n")
    asyncio.run(complete_response_example())