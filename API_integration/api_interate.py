from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
 

load_dotenv()

api_key = os.getenv("API_KEY")

llm = ChatGroq(model="qwen/qwen3.8-27b",api_key=api_key)

response = llm.invoke("What do you know about me?")
print(response.content)