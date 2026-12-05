from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

llm = ChatOllama(model="llama3.2:latest")
parser = StrOutputParser()

question_prompt_template = ChatPromptTemplate.from_template("explaine me in simple 3 line: \n {question}")
feedback_prompt_template = ChatPromptTemplate.from_template("Question: {question}\n response: {response} give me a rating on the response")

explain_chain = question_prompt_template|llm|parser

feedback_chain = RunnablePassthrough.assign(response = explain_chain) | feedback_prompt_template | llm | parser

print(feedback_chain.invoke({"question":"tell me about skoda octavia vrs?"}))