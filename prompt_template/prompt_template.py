from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
prompt_template = ChatPromptTemplate.from_messages([
    ("system","Act like a {subject} teacher, give responses in one line."),
    ("user","{question}")
])

promt = prompt_template.invoke({"subject":"physics",
                                "question":"What is Gravity?"})

llm = ChatOllama(model="llama3.2:latest")
response = llm.invoke(promt)

print(response.content)

parser = StrOutputParser() #converts raw response into human readable format.
print(parser.invoke(response))



#OR

response = parser.invoke(llm.invoke(prompt_template.invoke({"subject":"physics",
                                "question":"What is Gravity?"}))) # parser.invoke(response) -- response = llm.invoke(promt) ---promt = prompt_template.invoke({"subject":"physics", "question":"What is Gravity?"})



#OR with runable sequence and Chain

#Runables
chain = RunnableSequence(prompt_template, llm, parser)
for chunk in chain.stream({"subject":"physics",
                        "question":"What is Gravity?"}):
    print(chunk, end="", flush=True)

#OR

#Chain
chain = prompt_template | llm | parser  #LCEL - Langchain Expression Language
for chunk in chain.stream({"subject":"physics",
                        "question":"What is Gravity?"}):
    print(chunk, end="", flush=True)
#OR    
# chain = ChatPromptTemplate.from_messages([
#     ("system","Act like a {subject} teacher, give responses in one line."),
#     ("user","{question}")
# ]) | llm |parser
# print ("chemistry: ",chain.invoke({"subject":"chemisry","question":"chemical formula for water?"}))