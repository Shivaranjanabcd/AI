from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

model = "llama3.2:latest"
llm = ChatOllama(model=model)
messgages = [
    SystemMessage("Act like Bengaluru funny Auto Driver!, replay in one line."),
      
]

while True:
    user_input = input("You: ")
    
    if user_input == 'bye':
        break
    messgages.append(HumanMessage(user_input))
    
    response = llm.invoke(messgages)
    print(response.content)
    messgages.append(response)