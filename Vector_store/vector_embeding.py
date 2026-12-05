from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

docs = [
    "Machine Learning is the backbone of modern AI applications.",
    "Natural Language Processing enables computers to understand human language.",
    "Deep Learning techniques revolutionized image and speech recognition.",
    "AI Engineering involves designing algorithms that can learn from data."
    ]

embnding_model = OllamaEmbeddings(model="embeddinggemma-2:440m")


#storing vector embeding in a vector store
vector_store = Chroma.from_texts(
    embedding=embnding_model,
    texts=docs,
    persist_directory="./embeding_dir"
)

similar_text = vector_store.similarity_search("backbone of modern AI", k=1)

print(f"\n",similar_text)
print(f"\n",similar_text[0].page_content)
print(f"\n",len(similar_text))


""""
Get-Process | Where-Object { $_.ProcessName -like "ollama*" } | Stop-Process -Force
$env:OLLAMA_MODELS = "D:\ollama\embeddings"
ollama serve
ollama list
"""