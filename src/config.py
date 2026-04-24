import os
import warnings
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings 

# 1. SILENCE EXTERNAL WARNINGS (Removes the Google & HF messages)
warnings.filterwarnings("ignore", category=FutureWarning, module="instructor")
warnings.filterwarnings("ignore", category=UserWarning, module="langchain")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

load_dotenv()

def get_env_variable(var_name):
    value = os.getenv(var_name)
    if not value:
        raise ValueError(f"{var_name} not found in .env file")
    return value

GROQ_API_KEY = get_env_variable("GROQ_API_KEY")

# 2. Initialize Components
# LLM: Groq is much faster than the standard Google API for RAGAS
llm = ChatGroq(
    model="Llama-3.1-8b-instant",
    groq_api_key=GROQ_API_KEY,
    temperature=0.1,
)

# Embeddings: Local execution (No API key needed)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Storage Definitions
CHROMA_PATH = "./chroma_db"
DATA_PATH = "./data/sample.txt"
COLLECTION_NAME = "ragas_learn"

print("✅ Environment and models initialized successfully.")