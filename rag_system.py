from fastapi import FastAPI
from pydantic import BaseModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain.chains.retrieval_qa.base import RetrievalQA
from dotenv import load_dotenv
import os

load_dotenv()

# Setup
openai_api_key = os.getenv("OPENAI_API_KEY")
qdrant_client = QdrantClient(
    host="roso040wkw8so0sg4sc4s4ow.207.244.226.234.sslip.io",
    port=80,
    api_key="yKRi9yNg0lT65Jy74iPQmd44pX4ConFer",
    timeout=120,
    prefer_grpc=False,
    https=False,
)

embeddings = OpenAIEmbeddings(
    openai_api_key=openai_api_key,
    openai_api_base="https://litellm.confer.today"
)

vector_store = QdrantVectorStore(
    client=qdrant_client,
    collection_name="moxi_anywhere",
    embedding=embeddings,
    validate_collection_config=False
)

llm = ChatOpenAI(
    model="gpt-4.1-nano",
    openai_api_key=openai_api_key,
    openai_api_base="https://litellm.confer.today"
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vector_store.as_retriever(search_kwargs={"k": 3})
)

app = FastAPI()

@app.get("/health")
def health_check():
    return {"status": "healthy"}

class QueryRequest(BaseModel):
    query: str

@app.post("/query")
def query_rag(request: QueryRequest):
    result = qa_chain.invoke({"query": request.query})
    return {"answer": result["result"]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
