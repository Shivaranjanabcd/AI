from langchain_unstructured import UnstructuredLoader

loader = UnstructuredLoader(web_url="https://docs.langchain.com/oss/python/integrations/document_loaders/unstructured_file")

docs = loader.load()

print(docs[-1])