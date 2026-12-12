"""AIWithVasishta | Manual Semantic Search + RAG
Copyright (c) 2026 AIWithVasishta. All rights reserved.
Install: pip install langchain-core langchain-text-splitters langchain-openai python-dotenv
Set OPENAI_API_KEY in your environment or .env file.
"""

import math
import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# STEP 1 - LOAD ENVIRONMENT VARIABLES
# Load the API key from the environment or .env file. Stop early if the key
# is missing.
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise EnvironmentError(
        "OPENAI_API_KEY was not found. Add it to your system environment "
        "variables or create a .env file."
    )

# STEP 2 - CREATE DOCUMENTS
# Each sample has ten lines and source/category metadata.
documents = [
    Document(
        page_content=(
            'Cricket is played between two teams of eleven players.\n'
            'Batters score runs by hitting the ball and running between wickets.\n'
            'Bowlers try to dismiss batters using different deliveries.\n'
            'Fielders help prevent runs and take catches.\n'
            'A boundary along the ground usually scores four runs.\n'
            'A ball hit over the boundary without bouncing scores six runs.\n'
            'Test cricket can last up to five days.\n'
            'One Day Internationals normally allow fifty overs per side.\n'
            'Twenty20 cricket normally allows twenty overs per side.\n'
            'Teamwork, timing and concentration are important cricket skills.'
        ),
        metadata={
            "source": "cricket.txt",
            "category": "Sports",
        },
    ),
    Document(
        page_content=(
            'Badminton is played with a racket and a shuttlecock.\n'
            'Players hit the shuttlecock over a net.\n'
            'Singles matches have one player on each side.\n'
            'Doubles matches have two players on each side.\n'
            'A rally ends when the shuttle lands or a fault occurs.\n'
            'A serve starts each rally.\n'
            'A smash is a fast downward attacking shot.\n'
            'A drop shot sends the shuttle close to the net.\n'
            'Good footwork helps players reach the shuttle quickly.\n'
            'Regular practice improves balance, accuracy and reaction time.'
        ),
        metadata={
            "source": "badminton.txt",
            "category": "Sports",
        },
    ),
    Document(
        page_content=(
            'India has schools, colleges and universities.\n'
            'Children learn subjects such as languages, mathematics and science.\n'
            'Primary education builds basic reading and numerical skills.\n'
            'Secondary education introduces more advanced subjects.\n'
            'Higher education includes degree and diploma programmes.\n'
            'Vocational education develops practical job-related skills.\n'
            'Schools may follow national or state education boards.\n'
            'Libraries support reading and independent learning.\n'
            'Digital resources can support classroom teaching.\n'
            'Teachers help students develop knowledge and critical thinking.'
        ),
        metadata={
            "source": "education.txt",
            "category": "Education",
        },
    ),
    Document(
        page_content=(
            'India offers mountains, beaches, forests and historic monuments.\n'
            'The Taj Mahal in Agra is known for its marble architecture.\n'
            'Jaipur is famous for its forts and palaces.\n'
            'Kerala is known for its backwaters and greenery.\n'
            'Goa attracts visitors with its beaches and heritage buildings.\n'
            'Hampi in Karnataka has remarkable historic ruins.\n'
            'The Himalayas offer scenic mountain landscapes.\n'
            'Kaziranga National Park is known for its wildlife.\n'
            'Visitors should respect local customs and protect natural sites.\n'
            'Planning transport and accommodation helps make travel easier.'
        ),
        metadata={
            "source": "tourism.txt",
            "category": "Travel",
        },
    ),
    Document(
        page_content=(
            'Agriculture supports many livelihoods in India.\n'
            'Rice and wheat are important food crops.\n'
            'Millets can grow in relatively dry conditions.\n'
            'Farmers choose crops based on soil, climate and water availability.\n'
            'Irrigation supplies water when rainfall is insufficient.\n'
            'Drip irrigation delivers water close to plant roots.\n'
            'Crop rotation can help maintain soil health.\n'
            'Composting adds organic matter to the soil.\n'
            'Weather forecasts help farmers plan agricultural activities.\n'
            'Storage and transport help move produce from farms to markets.'
        ),
        metadata={
            "source": "farming.txt",
            "category": "Agriculture",
        },
    ),
    Document(
        page_content=(
            'Space exploration helps scientists study the universe.\n'
            'Satellites orbit Earth and collect useful information.\n'
            'Communication satellites help transmit signals over long distances.\n'
            'Weather satellites observe clouds and atmospheric conditions.\n'
            'Navigation satellites help receivers estimate their location.\n'
            'Telescopes collect light from distant objects.\n'
            "Rockets carry spacecraft beyond Earth's atmosphere.\n"
            'Robotic spacecraft can explore planets and moons.\n'
            'Solar panels provide power for many satellites.\n'
            'Space research encourages advances in science and engineering.'
        ),
        metadata={
            "source": "space.txt",
            "category": "Science",
        },
    ),
]

# STEP 3 - SPLIT DOCUMENTS
# Split longer documents; metadata travels with each chunk.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=250, chunk_overlap=40
)
chunks = splitter.split_documents(documents)
print("Documents:", len(documents))
print("Chunks:", len(chunks))

# STEP 4 - CREATE EMBEDDING MODEL
# Use the same model for documents and questions.
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# STEP 5 - EMBED DOCUMENT CHUNKS
# One vector per chunk, in the same order.
chunk_texts = [chunk.page_content for chunk in chunks]
document_vectors = embeddings.embed_documents(chunk_texts)

# STEP 6 - STORE VECTORS IN A PYTHON LIST
# Keep each vector with its original text and metadata.
vector_records = []
for index, (chunk, vector) in enumerate(
    zip(chunks, document_vectors), start=1
):
    vector_records.append({
        "chunk_id": index,
        "page_content": chunk.page_content,
        "metadata": chunk.metadata,
        "vector": vector,
    })
print("Stored records:", len(vector_records))

# Define reusable functions and the LLM chain before the question loop.

# STEP 9 - COSINE SIMILARITY
# Compare vector directions manually.
def cosine_similarity(a, b):
    if len(a) != len(b):
        raise ValueError("Vector dimensions must match")

    dot_product = sum(x * y for x, y in zip(a, b))
    magnitude_a = math.sqrt(sum(x * x for x in a))
    magnitude_b = math.sqrt(sum(y * y for y in b))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Cosine similarity requires non-zero vectors")

    return dot_product / (magnitude_a * magnitude_b)

# STEP 10 - MERGE FLOWS AND RETRIEVE TOP-K
# Compare the query with every record in the list.
def semantic_search(query_vector, records, top_k=3):
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    results = []
    for record in records:
        score = cosine_similarity(
            query_vector, record["vector"]
        )
        results.append({
            "chunk_id": record["chunk_id"],
            "text": record["page_content"],
            "metadata": record["metadata"],
            "cosine_similarity": score,
        })
    return sorted(
        results,
        key=lambda item: item["cosine_similarity"],
        reverse=True,
    )[:top_k]

# STEP 13 - CREATE LLM AND PROMPT
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = ChatPromptTemplate.from_template(
    """Answer using only the supplied context.
If the answer is missing, say you do not have
 enough information in the provided documents.

Context:
{context}

Question:
{question}

Answer:"""
)
chain = prompt | llm | StrOutputParser()

# STEP 7 - ACCEPT MULTIPLE USER QUESTIONS
exit_commands = {"quit", "exit", "stop", "q", "bye", "end"}

print("\nWelcome to AIWithVasishta Semantic Search & RAG")
print("Type quit, exit, stop, q, bye or end to terminate.")

while True:
    question = input("\nEnter your question: ").strip()

    if question.lower() in exit_commands:
        print("\nThank you for using AIWithVasishta.")
        print("Learn | Understand | Implement | Share")
        break

    if not question:
        print("Please enter a valid question.")
        continue

    # STEP 8 - CREATE QUERY EMBEDDING
    query_vector = embeddings.embed_query(question)

    # STEP 10 - RETRIEVE TOP-K SIMILAR CHUNKS
    results = semantic_search(query_vector, vector_records, top_k=3)

    # STEP 11 - DISPLAY SEARCH RESULTS
    print("\n" + " TOP-K SIMILAR CHUNKS ".center(70, "="))

    for rank, result in enumerate(results, start=1):
        print(f"\nMATCH {rank}")
        print("-" * 70)
        print("Chunk ID:", result["chunk_id"])
        print(f"Cosine Similarity: {result['cosine_similarity']:.4f}")
        print("Metadata:", result["metadata"])
        print("Content:", result["text"])

    # STEP 12 - BUILD CONTEXT
    context = "\n\n".join(
        f"Source: {r['metadata']['source']}\n"
        f"Category: {r['metadata']['category']}\n"
        f"Content: {r['text']}"
        for r in results
    )

    # STEP 14 - GENERATE AND DISPLAY FINAL ANSWER
    final_answer = chain.invoke({
        "context": context,
        "question": question,
    })

    print("\n" + " FINAL RESULT ".center(70, "="))
    print(f"\nQuestion: {question}")
    print(f"\nAnswer: {final_answer}")
    print("\n" + "=" * 70)
