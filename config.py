import os
from dotenv import load_dotenv

load_dotenv()

# OpenAI API
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")   # set in .env or export as env var
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Experiment settings
MAX_PER_SPLIT = 3           # number of dataset examples to run per split (small sample)
MAX_QUESTIONS_PER_EXAMPLE = 20  # cap questions per example to control cost
TOP_K = 5                   # retrieval top-k for RAG and AWS strategies
MAX_SESSION_CHARS = 8000    # max characters of a single session sent to LLM

# Embedding model (OpenAI) — used by RAG and AWS strategies
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIM = 1536  # text-embedding-3-small default output dimension

# AWS configuration
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
DYNAMODB_TABLE = os.getenv("DYNAMODB_TABLE", "memory_agent_facts")
S3_BUCKET = os.getenv("S3_BUCKET", "memory-agent-raw")

# Results directory
RESULTS_DIR = "results"
