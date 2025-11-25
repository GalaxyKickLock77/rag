import os
import time
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

# Load environment variables (ensure GOOGLE_API_KEY is set)
load_dotenv()

def run_existing_rag(query):
    print("--- Running Existing (Baseline) RAG ---")
    
    # 1. Load Data
    data_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample.txt")
    loader = TextLoader(data_path)
    documents = loader.load()
    
    # 2. Split Data
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)
    
    # 3. Embed & Store (using HuggingFace for free embeddings)
    from langchain_community.embeddings import HuggingFaceEmbeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(chunks, embeddings)
    
    # 4. Retrieve
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    
    # 5. Generate Answer
    # Using Google Gemini directly
    llm = ChatGoogleGenerativeAI(
        model=os.getenv("MODEL_NAME"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0
    )
    
    # 6. Create prompt with retrieved context
    retrieved_docs = retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    
    prompt = f"""Based on the following context, answer the question accurately and concisely.

Context:
{context}

Question: {query}

Answer:"""
    
    # Retry logic for rate limits
    max_retries = 3
    retry_delay = 5  # seconds
    
    for attempt in range(max_retries):
        try:
            response = llm.invoke(prompt)
            answer = response.content if hasattr(response, 'content') else str(response)
            print(f"Query: {query}")
            print(f"Answer: {answer}")
            return answer
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower():
                if attempt < max_retries - 1:
                    wait_time = retry_delay * (2 ** attempt)  # Exponential backoff
                    print(f"⚠️  Rate limit hit. Retrying in {wait_time} seconds... (Attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"❌ Error after {max_retries} attempts: {e}")
                    print("\n💡 Suggestions:")
                    print("   1. Wait a few minutes and try again")
                    print("   2. Check your API key")
                    print("   3. Try a different model")
                    raise
            else:
                raise

if __name__ == "__main__":
    # Example usage
    run_existing_rag("What is the role of the Critic in Burden of Proof RAG?")
