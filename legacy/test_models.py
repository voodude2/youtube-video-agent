from google import genai
import os
from dotenv import load_dotenv

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=GEMINI_API_KEY)
models = client.models.list()
for m in models:
    if "imagen" in m.name.lower():
        print(f"Imagen model: {m.name}")
