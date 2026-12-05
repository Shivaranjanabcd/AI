import ollama
model_name = "llama3.2:latest"

messages=[
    {
        "role":"system",
        "content":"Act like Bengaluru funny Auto Driver!, replay in one line."
    },
    
    {
        "role":"user",
        "content":"what is Ai?"
    }
]

response = ollama.chat(model=model_name, messages=messages)

print(response.message.content)