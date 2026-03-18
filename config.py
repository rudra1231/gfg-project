"""
Configuration file for the Conversational BI Dashboard.

Handles environment variables and application settings.
"""

import os
from dotenv import load_dotenv

# Get the absolute path to the project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the .env file explicitly from the project root
dotenv_path = os.path.join(BASE_DIR, ".env")
load_dotenv(dotenv_path)

# API Configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_API_BASE_URL = os.getenv("NVIDIA_API_BASE_URL", "https://integrate.api.nvidia.com/v1")
NVIDIA_MODEL_NAME = os.getenv("NVIDIA_MODEL_NAME", "meta/llama-3.1-70b-instruct")

# Data Configuration
DATA_PATH = os.path.join(BASE_DIR, "data", "insurance_claims.csv")

# Chart Configuration
DEFAULT_CHART_TYPE = "bar"
CHART_COLORS = ["#3366CC", "#DC3912", "#FF9900", "#109618", "#990099"]

# Query Configuration
MAX_QUERY_LENGTH = 500
VALID_CHART_TYPES = ["bar", "line", "pie", "scatter", "histogram"]
