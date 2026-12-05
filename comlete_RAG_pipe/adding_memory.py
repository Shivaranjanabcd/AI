import os
from dotenv import load_dotenv

from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

load_dotenv()
embedding_model = OllamaEmbeddings(model="embeddinggemma-2:440m")

if os.path.exists("./VectorStore"):
    vector_store = Chroma(
        embedding_function=embedding_model, persist_directory="VectorStore"
    )
    print("vector already exsists!")
else:
    # Document Loading
    loader = UnstructuredLoader(file_path="./kaveri-hospital-handbook (1).pdf")
    docs = loader.load()
    # print(docs[:2])

    # Document Splitting
    # full_text = "\n".join(doc.page_content for doc in docs)
    pages = {}

    for doc in docs:
        page = doc.metadata.get("page_number", 0)
        pages[page] = pages.get(page, "") + doc.page_content + "\n"
    # print(docs[:1000])

    document = [
        Document(page_content=page_content, meta_data={"page_number": page_number})
        for page_number, page_content in pages.items()
    ]  # creating Document by pages dictionary with the help of Document()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    chunks = splitter.split_documents(document)
    # print(chunks[:3])
    # print(len(chunks))

    vector_store = Chroma.from_documents(
        embedding=embedding_model, documents=chunks, persist_directory="VectorStore"
    )

rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's question so it makes sense without the chat history. "
            "Replace words like he, she, it and that with what they refer to. "
            "Do NOT answer it. Return only the question.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant for Kaveri Hospital.\n"
            "Answer the question using ONLY the context below.\n"
            'If the answer is not in the context, say "I don\'t know based on the document."\n'
            "After every fact, cite the page it came from, like this: [page 3]\n\n"
            "Context:\n{context}",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{question}"),
    ]
)


# prompt = ChatPromptTemplate.from_template(
#     "You are a helpful assistant for Kaveri Hospital.\n"
#     "Answer the question using ONLY the context below.\n"
#     'If the answer is not in the context, say "I don\'t know based on the document."\n\n'
#     "Context:\n{context}\n\n"
#     "Question: {question}"
# )

parser = StrOutputParser()

api_key = os.getenv("API_KEY")

llm_model = ChatGroq(
    # ChatOpenAI(
    # model="moonshotai.kimi-k2.5",
    # base_url="https://bedrock-mantle.ap-southeast-2.api.aws/v1",
    # api_key=api_key)
    model="qwen/qwen3.8-27b",
    api_key=api_key,
)

# rag_chain = prompt | llm_model | parser

rewrite_chat = rewrite_prompt | llm_model | parser
answer_chat = answer_prompt | llm_model | parser
chat_history = []


while True:
    query = input("You: ")
    search_query = ""
    if chat_history:
        search_query = rewrite_chat.invoke(
            {"chat_history": chat_history, "question": query}
        )
    else:
        search_query = query

    relevent_docs = vector_store.similarity_search(query=search_query, k=4)

    context = ""
    for doc in relevent_docs:
        page_number = doc.metadata.get("page_number", 0)
        context += f"[page {page_number}] \n {doc.page_content}\n\n"
    print(context)

    response = ""
    for chunk in answer_chat.stream(
        {"context": context, "chat_history": chat_history, "question": search_query}
    ):
        print(chunk, end="", flush=True)
        response += chunk
    chat_history.append(HumanMessage(query))
    chat_history.append(AIMessage(response))
    print(f"Assistant: {response}\n")
