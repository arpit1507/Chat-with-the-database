import json
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import os

def load_documents():
    documents = []

    file_paths = []
    
    for file in os.listdir("./document"):
        if file.endswith(".json"):
            file_paths.append(os.path.join("./document", file))


    for path in file_paths:
        with open(path) as f:
            data = json.load(f)

        # Document in RAG Pipeline is Used to Give Structured Information to the Emnbeddings 
        documents.append(
            Document(
                page_content=f"""
                Dataset: {data['dataset_name']}
                Description: {data['description']}
                Use cases: {', '.join(data['use_cases'])}
                Table: {data['table_name']}
                """,
                metadata={"dataset": data["dataset_name"]}
            )
        )

        for col, desc in data["columns"].items():
            documents.append(
                Document(
                    page_content=f"{col}: {desc} (Dataset: {data['dataset_name']})",
                    metadata={
                        "dataset": data["dataset_name"],
                        "column": col
                    }
                )
            )

    return documents


def create_retriever():
    docs = load_documents()

    ## The  Documents are stored as Embeddings into The Vector Store
    vectorstore = FAISS.from_documents(
        docs,
        embedding=OllamaEmbeddings(model="nomic-embed-text")  # specify model
    )

    # The Retriver Function will return the two highest similarity search scoring documents
    return vectorstore.as_retriever(search_kwargs={"k": 2})
