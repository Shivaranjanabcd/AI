from google import genai
from google.genai import types

client = genai.Client()
system_prompt = "You are a friendly assistant."
messages = []

while True:
    user_input = input("You: ")
    if user_input.strip().lower() == "bye":
        break

    messages.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_input)],
        )
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=messages,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
        ),
    )

    print(f"Assistant: {response.text}")
    messages.append(
        types.Content(
            role="model",
            parts=[types.Part.from_text(text=response.text)],
        )
    )