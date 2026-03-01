# ============================================================
# AZURE RAG SYSTEM - ALZHEIMER'S QA
# ============================================================

import os
import sys
import warnings
warnings.filterwarnings("ignore")

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings


# ============================================================
# STEP 1: LOAD TEXT FILES
# ============================================================

file_paths = [
    "alzheimers_1.txt",
    "alzheimers_2.txt",
    "alzheimers_3.txt"
]

documents = []

for path in file_paths:
    if not os.path.exists(path):
        sys.exit(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    documents.append(
        Document(
            page_content=text,
            metadata={"source": path}
        )
    )

print(f"\nLoaded {len(documents)} text files")


# ============================================================
# STEP 2: CHUNKING
# ============================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

texts = text_splitter.split_documents(documents)
print(f"Created {len(texts)} chunks")


# ============================================================
# STEP 3: AZURE MODEL CONFIGURATION
# ============================================================

endpoint = input("Azure Endpoint (https://...): ").strip()
api_key = input("Azure API Key: ").strip()
chat_deployment = input("Chat Deployment Name: ").strip()
embedding_deployment = input("Embedding Deployment Name: ").strip()

embeddings = AzureOpenAIEmbeddings(
    azure_endpoint=endpoint,
    api_key=api_key,
    azure_deployment=embedding_deployment,
    api_version="2024-02-01"
)

llm = AzureChatOpenAI(
    azure_endpoint=endpoint,
    api_key=api_key,
    azure_deployment=chat_deployment,
    api_version="2024-02-01",
    temperature=0
)


# ============================================================
# STEP 4: VECTOR DATABASE
# ============================================================

vectorstore = Chroma.from_documents(
    texts,
    embedding=embeddings,
    collection_name="alz_rag_azure"
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
)

print("\nAzure RAG System Ready")


# ============================================================
# STEP 5: QA LOOP
# ============================================================

while True:

    query = input("\nAsk a question (type 'exit' to stop): ")

    if query.lower() == "exit":
        break

    docs = retriever.invoke(query)

    if not docs:
        print("\nAnswer not found in provided document.")
        continue

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a medical QA assistant.

Use ONLY the provided context.
If the answer is not clearly present, say:
Answer not found in provided document.

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content.strip())

    print("\nSource Files:")
    for doc in docs:
        print("Source:", doc.metadata.get("source"))

print("\nSystem stopped.")