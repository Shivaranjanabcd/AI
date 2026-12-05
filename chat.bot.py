import ollama
model = "llama3.2:latest"

messages = [{
    "role":"system",
    "content":"your a friendly assistance"
}]

while True:
    user_input = input("You: ")
    if user_input =='bye':
        break
    input_message = {
        "role":"user",
        "content":user_input
        }
    messages.append(input_message)
    
    response = ollama.chat(model= model, messages=messages).message.content
    # response = response.message.content
    print(f"Assistance: {response}")
    Assistant_role = {"role":"assistant","content":response}
    messages.append(Assistant_role)
    
    print(messages)