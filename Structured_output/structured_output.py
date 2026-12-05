from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from typing import List
    

llm = ChatOllama(model="llama3.2:latest")

class book(BaseModel):
    
    name : str = Field(description="name of the book")
    author : str = Field(description="name of the author")
    published : int = Field(description="year of publidhed")
    
structure_output = llm.with_structured_output(book)

response = structure_output.invoke("best sci-fi book") #top 3 sci-fi books --> still gives one book
print(response)
print(type(response))

#multilevel output
class bookcollection(BaseModel):
    
    books : List[book] = Field(description="list of sci-fi books")

structure_output = llm.with_structured_output(bookcollection)
response = structure_output.invoke("Top 3 Sci-fi books")
print(response.model_dump()) #converts into dictionary