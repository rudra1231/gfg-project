"""
LLM Engine Module.

Handles interaction with the Groq API (Llama 3) for converting
natural language queries into structured visualization instructions.
"""

import os
import json
from typing import Any, Dict

from groq import Groq
from openai import OpenAI

# Global Groq client instance
client = None
ACTIVE_PROVIDER = "groq"
MODEL_NAME = "llama-3.3-70b-versatile"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


def initialize_llm(
    api_key: str,
    provider: str = "groq",
    model_name: str = None,
    base_url: str = None,
):
    """
    Initialize the configured LLM client with the provided API key.

    Args:
        api_key: Provider API key
    """
    global ACTIVE_PROVIDER
    global MODEL_NAME
    global client

    if not api_key:
        raise ValueError("API key is empty or not provided.")

    provider = str(provider or "groq").strip().lower()
    if provider not in {"groq", "nvidia"}:
        raise ValueError(f"Unsupported LLM provider '{provider}'.")

    ACTIVE_PROVIDER = provider

    if provider == "groq":
        MODEL_NAME = model_name or "llama-3.3-70b-versatile"
        client = Groq(api_key=api_key)
    else:
        MODEL_NAME = model_name or "meta/llama-3.1-70b-instruct"
        client = OpenAI(api_key=api_key, base_url=base_url or NVIDIA_BASE_URL)


def _chat_completion(messages: list, temperature: float, max_completion_tokens: int):
    """Create a chat completion using the active provider-specific client."""
    global client
    if client is None:
        raise RuntimeError("LLM not initialized. Call initialize_llm() first.")

    kwargs = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
    }

    if ACTIVE_PROVIDER == "groq":
        kwargs["max_completion_tokens"] = max_completion_tokens
    else:
        kwargs["max_tokens"] = max_completion_tokens

    return client.chat.completions.create(**kwargs)


def __get_system_prompt() -> str:
    """Read the system prompt from the prompts directory."""
    prompt_path = os.path.join(os.path.dirname(__file__), '..', 'prompts', 'system_prompt.txt')
    try:
        with open(prompt_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return "Convert query to JSON with chart_type, x_axis, y_axis, filters, metrics, group_by, sort, limit."


def generate_visualization_instructions(query: str, schema: dict, previous_query: str = None, previous_instruction: dict = None) -> Dict[str, Any]:
    """
    Generate visualization instructions from natural language query using Groq.
    Supports conversational memory if previous context is provided.
    """
    global client
    if client is None:
        raise RuntimeError("LLM not initialized. Call initialize_llm() first.")
        
    system_instruction = __get_system_prompt()
    
    context_str = ""
    if previous_query and previous_instruction:
        context_str = f"""
    PREVIOUS USER QUERY: {previous_query}
    PREVIOUS GENERATED JSON INTENT: {json.dumps(previous_instruction)}
    
    The user is asking a follow-up question. If their new query is a modification (like "filter this for X" or "change it to a pie chart"), apply those changes to the PREVIOUS GENERATED JSON INTENT and return the updated JSON. If the new query is a completely disconnected topic, ignore the previous intent and start fresh.
        """
    
    prompt = f"""
    DATA SCHEMA:
    {json.dumps(schema, indent=2)}
    {context_str}
    
    NEW USER QUERY:
    {query}
    
    OUTPUT RAW VALID JSON ONLY. NO MARKDOWN. NO BACKTICKS. NO EXPLANATIONS.
        """
    
    try:
        completion = _chat_completion(
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_completion_tokens=800,
        )
        
        response_text = completion.choices[0].message.content.strip()
        
        # Clean up markdown formatting if the model accidentally included it
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
            
        instructions = json.loads(response_text.strip())
        return instructions
        
    except json.JSONDecodeError as e:
        print(f"Failed to parse LLM response as JSON. Response: {response_text}")
        raise ValueError("The LLM returned an invalid format. Please try rephrasing the query.") from e
    except Exception as e:
        raise RuntimeError(f"Groq API Generation failed: {str(e)}") from e


def generate_multi_chart_instructions(query: str, schema: dict, previous_query: str = None, previous_charts: list = None) -> dict:
    """
    Generate multiple visualization instructions from a single natural language query.
    Returns dict with 'charts' list and 'follow_up_suggestions' list.
    """
    global client
    if client is None:
        raise RuntimeError("LLM not initialized. Call initialize_llm() first.")
        
    system_instruction = __get_system_prompt()
    
    context_str = ""
    if previous_query and previous_charts:
        context_str = f"""
    PREVIOUS USER QUERY: {previous_query}
    PREVIOUS CHART INTENTS: {json.dumps(previous_charts)}
    
    If the new query is a follow-up or refinement, modify the previous charts accordingly. If it is a new topic, generate fresh charts.
        """
    
    prompt = f"""
    DATA SCHEMA:
    {json.dumps(schema, indent=2)}
    {context_str}
    
    NEW USER QUERY:
    {query}
    
    OUTPUT RAW VALID JSON ONLY. NO MARKDOWN. NO BACKTICKS. NO EXPLANATIONS.
    """
    
    try:
        completion = _chat_completion(
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_completion_tokens=2000,
        )
        
        response_text = completion.choices[0].message.content.strip()
        
        # Clean up any accidental markdown
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
            
        result = json.loads(response_text.strip())
        
        # Validate structure
        if "charts" not in result:
            # If old format (single chart), wrap it
            result = {"charts": [result], "follow_up_suggestions": [], "error": None}
            
        return result
        
    except json.JSONDecodeError as e:
        raise ValueError(f"The LLM returned an invalid format. Please try rephrasing the query.") from e
    except Exception as e:
        raise RuntimeError(f"Groq API Generation failed: {str(e)}") from e


def generate_insights(data_summary: dict, instruction: dict) -> str:
    """
    Generate textual insights from data summary using Groq.
    """
    global client
    if client is None:
        raise RuntimeError("LLM not initialized.")
        
    prompt = f"""
    You are an expert data analyst. Based on the following data summary and the user's visualization setup, 
    provide a brief, 2-3 sentence insight or conclusion about what this data tells us.
    Be punchy, professional, and highlight the most interesting metric or trend.
    Do not use introductory filler like "Based on the data". Just state the insight.
    
    Data Summary: {json.dumps(data_summary, indent=2)}
    Visualization Intent: {json.dumps(instruction, indent=2)}
    """
    
    try:
        completion = _chat_completion(
            messages=[
                {"role": "system", "content": "You are a senior data analyst. You give punchy insights."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_completion_tokens=300,
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        return f"Insight generation failed. Please see the raw data above. (Error: {str(e)})"
