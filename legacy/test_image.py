from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=GEMINI_API_KEY)

try:
    print("Trying generate_content with imagen-4.0-generate-001...")
    result = client.models.generate_content(
        model="imagen-4.0-generate-001",
        contents="A photorealistic golden retriever",
        config=types.GenerateContentConfig(
            image_config=types.ImageConfig(
                aspect_ratio="16:9"
            )
        )
    )
    print("Success with generate_content!")
except Exception as e:
    print(f"Error 4.0: {e}")
