"""Pinecone policy retrieval and thread-isolated semantic memory.

This module has no offline fallback: Pinecone stores the vectors and Amazon
Bedrock generates the embeddings used by both retrieval and memory operations.
"""

# Creates deterministic vector IDs from thread/key combinations.
import hashlib

# Serializes Bedrock requests and deserializes Bedrock responses.
import json

# Sleep is used while waiting for an asynchronously provisioned Pinecone index.
import time

# Caches the Pinecone client and index helper so they are not rebuilt repeatedly.
from functools import lru_cache

# Supplies API credentials and service/model configuration from environment settings.
from app.config import settings

# Pinecone and Bedrock embeddings must both use this exact vector width.
DIM = 1024

@lru_cache(maxsize=1)
def client():
    """Create and cache one authenticated Pinecone client."""

    # Lazy import keeps the Pinecone SDK from loading until a vector operation runs.
    from pinecone import Pinecone

    # Refuse to create an unauthenticated client and report the exact missing setting.
    if not settings.pinecone_api_key:
        raise RuntimeError('PINECONE_API_KEY is required')

    # Pinecone uses this key to authorize index creation, writes, and queries.
    return Pinecone(api_key=settings.pinecone_api_key)

def ensure_index():
    """Create a serverless Pinecone index if needed, then wait until it is ready."""

    # ServerlessSpec declares the cloud and region where Pinecone should provision
    # the index. It is used because ServerlessSpec gives Pinecone managed,
    # automatically scaling infrastructure: this application does not create or
    # maintain servers, nodes, storage clusters, or capacity configuration.
    from pinecone import ServerlessSpec

    # Reuse the authenticated Pinecone client for index listing and provisioning.
    pc = client()

    # If the configured index does not already exist, create it with matching vectors.
    if settings.pinecone_index not in pc.list_indexes().names():
        pc.create_index(
            name=settings.pinecone_index,
            dimension=DIM,
            metric='cosine',
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            ),
        )

    # Provisioning is asynchronous, so poll status for up to 60 attempts.
    for _ in range(60):
        # Fetch the current index metadata, including dimension and readiness.
        info = pc.describe_index(settings.pinecone_index)

        # A dimension mismatch would make every later embedding unwriteable or wrong.
        if info.dimension != DIM:
            raise RuntimeError(f'Pinecone index has dimension {info.dimension}; expected {DIM}')

        # Only return once Pinecone reports that the index can serve operations.
        if info.status.get('ready'):
            return pc.Index(settings.pinecone_index)

        # Wait two seconds before polling readiness again.
        time.sleep(2)

    # Fail clearly instead of returning an index that may still be unavailable.
    raise RuntimeError('Pinecone index not ready within 120 seconds')

@lru_cache(maxsize=1)
def index():
    """Create or return the one cached Pinecone index helper."""

    # Ensures a single index object is reused after its first successful creation.
    return ensure_index()

def embedding(text):
    """Convert text to a normalized 1024-value vector using Amazon Bedrock."""

    # Lazy import avoids initializing the AWS client when memory functions are unused.
    from app.services.aws_client import bedrock_runtime_client

    # Bedrock receives the source text and explicit output constraints.
    body = json.dumps({
        'inputText': text,
        'dimensions': DIM,
        'normalize': True,
    })

    # Invoke the configured Bedrock model and ask for JSON request/response handling.
    r = bedrock_runtime_client().invoke_model(
        modelId=settings.bedrock_embed_model,
        body=body,
        contentType='application/json',
        accept='application/json',
    )

    # Read the streaming response body and extract its numeric embedding array.
    vector = json.loads(r['body'].read())['embedding']

    # Stop before Pinecone if the model changed dimensions and broke index compatibility.
    if len(vector) != DIM:
        raise RuntimeError('Embedding dimension mismatch')

    # Return the validated vector for a Pinecone upsert or similarity query.
    return vector

# ---------------------------------------------------------------------------
# POLICY OPERATIONS: company-policy namespace
# Used for shared company policy documents that are available to all threads.
# ---------------------------------------------------------------------------
def seed_policies(docs):
    """Embed each policy document and store it in the company-policy namespace."""

    # Reuse the ready index for every policy write in this batch.
    idx = index()

    # Iterate so every document receives a stable ID, embedding, and searchable metadata.
    for doc in docs:
        # Combine title and body so retrieval sees both policy identity and its instructions.
        content = f"{doc['title']}\n{doc['body']}"

        # Upsert inserts a new policy or replaces an existing policy with the same ID.
        idx.upsert(
            vectors=[{
                'id': str(doc['id']),
                'values': embedding(content),
                'metadata': {
                    'text': content,
                    'title': doc['title'],
                },
            }],
            namespace='company-policy',
            # Namespace above identifies this as POLICY data, shared across threads.
        )

    # Report the processed count and namespace for startup/status diagnostics.
    return {'indexed': len(docs), 'namespace': 'company-policy'}

def search_policies(question, top_k=4):
    """Find the policy passages that are semantically closest to a question."""

    # Search only the company-policy namespace so customer memory cannot contaminate it.
    result = index().query(
        vector=embedding(question),
        top_k=top_k,
        include_metadata=True,
        namespace='company-policy',
        # Namespace above restricts this query to POLICY documents only.
    )

    # Return readable metadata only, skipping incomplete Pinecone matches.
    return [
        match.metadata['text']
        for match in result.matches
        if match.metadata and match.metadata.get('text')
    ]

# ---------------------------------------------------------------------------
# MEMORY OPERATIONS: customer-memory namespace
# Used for facts stored separately for each support thread/customer session.
# ---------------------------------------------------------------------------
def upsert_fact(thread_id, key, value):
    """Create or replace a remembered fact for one support thread."""

    # The text is what Bedrock embeds and what search results later return.
    text = f'{key}: {value}'

    # Hashing thread and key creates a stable ID without storing raw identifiers.
    # Reusing the ID for a later update makes the fact an overwrite rather than a duplicate.
    vector_id = hashlib.sha256(f'{thread_id}:{key}'.encode()).hexdigest()

    # Store in the separate customer-memory namespace and retain thread/key metadata.
    index().upsert(
        vectors=[{
            'id': vector_id,
            'values': embedding(text),
            'metadata': {
                'text': text,
                'thread_id': thread_id,
                'key': key,
            },
        }],
        namespace='customer-memory',
        # Namespace above identifies this as thread/customer MEMORY data.
    )

def search_memories(thread_id, question, top_k=5):
    """Retrieve semantic memories belonging only to the requested thread."""

    # The metadata filter is passed to Pinecone so unrelated thread vectors are excluded.
    result = index().query(
        vector=embedding(question),
        top_k=top_k,
        include_metadata=True,
        namespace='customer-memory',
        # Namespace above restricts this query to customer-memory facts.
        filter={'thread_id': {'$eq': thread_id}},
        # Thread filter keeps memory isolated to the active support session.
    )

    # Return only text-bearing matches for safe use in the support response flow.
    return [
        match.metadata['text']
        for match in result.matches
        if match.metadata and match.metadata.get('text')
    ]