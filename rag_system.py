from fastapi import FastAPI
from pydantic import BaseModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from qdrant_client import QdrantClient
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
    validate_collection_config=False,
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

llm = ChatOpenAI(
    model="gpt-4.1-nano",
    openai_api_key=openai_api_key,
    openai_api_base="https://litellm.confer.today"
)

prompt = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
{context}

Question: {question}

Answer:"""
)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

app = FastAPI()


@app.get("/health")
def health_check():
    return {"status": "healthy"}


class QueryRequest(BaseModel):
    query: str


@app.post("/query")
def query_rag(request: QueryRequest):
    result = rag_chain.invoke(request.query)
    return {"answer": result}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
