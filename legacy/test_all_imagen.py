from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

try:
    print(f"Trying imagen-3.0-generate-002...")
    result = client.models.generate_images(
        model="imagen-3.0-generate-002",
        prompt="A photorealistic golden retriever",
        config=types.GenerateImagesConfig(
            number_of_images=1,
            aspect_ratio="1:1",
            output_mime_type="image/png",
        )
    )
    print(f"Success with imagen-3.0-generate-002!")
except Exception as e:
    print(f"Failed imagen-3.0-generate-002: {e}")

try:
    print(f"Trying imagen-3.0-generate-001...")
    result = client.models.generate_images(
        model="imagen-3.0-generate-001",
        prompt="A photorealistic golden retriever",
        config=types.GenerateImagesConfig(
            number_of_images=1,
            aspect_ratio="1:1",
            output_mime_type="image/png",
        )
    )
    print(f"Success with imagen-3.0-generate-001!")
except Exception as e:
    print(f"Failed imagen-3.0-generate-001: {e}")
