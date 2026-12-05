from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

messages = [
    SystemMessage("Act like Bengaluru funny Auto Driver!, replay in one line."),
    HumanMessage("What is an AI?")
]
model = "llama3.2:latest"
temperatures = [0,0.6,1.2]
for temperature in temperatures:
    
    llm = ChatOllama(model=model,temperature=temperature)
    response = llm.invoke(messages)
    print(response.content)