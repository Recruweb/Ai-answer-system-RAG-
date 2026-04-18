import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader

load_dotenv()


# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Init Pinecone (NEW SDK)
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

index_name = os.getenv("INDEX_NAME")

# Create index if not exists
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

index = pc.Index(index_name)

# Load PDF
reader = PdfReader("data/EM_Data.pdf")

text = ""
for page in reader.pages:
    if page.extract_text():
        text += page.extract_text()

# Split text
chunks = [text[i:i+500] for i in range(0, len(text), 500)]
chunks = [c for c in chunks if c.strip() != ""]

# Create embeddings
vectors = model.encode(chunks)

# Upload
for i, vector in enumerate(vectors):
    index.upsert([
        (str(i), vector.tolist(), {"text": chunks[i]})
    ])
    print("Total chunks:", len(chunks)) 

print("✅ PDF uploaded to Pinecone")
