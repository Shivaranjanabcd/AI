from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel


article = """
    The Octavia vRS 240 usually refers to the Octavia vRS 245 (245 PS / ~242 bhp), 
    or occasionally a modified Mk2 Octavia vRS tuned to ~240 bhp or a 240 PS European variant. 
    In India, the factory performance trim is widely known as the Octavia vRS 245.
"""


llm = ChatOllama(model="llama3.2:latest")
parser = StrOutputParser()
chain_1 = ChatPromptTemplate.from_template("explain me in 2 line: \n {text}") | llm | parser
chain_2 = ChatPromptTemplate.from_template("tell me the power figure after stage3 mods: \n {text}") | llm | parser
chain_3 = ChatPromptTemplate.from_template("list me the parts needed for stage3 mods: {text}") | llm | parser

chain = RunnableParallel(oct = chain_1, power = chain_2, m_list = chain_3)

result = chain.invoke({"text":article})

for k,v in result.items():
    print(k,v)