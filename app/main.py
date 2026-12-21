"""FastAPI API: real cloud services, durable conversation, isolated Pinecone memory."""

# To Execute the fiel ==> uv run uvicorn app.main:app --reload
# UUIDs create conversation IDs, JSON supports payload handling, and logging reports failures.
import uuid, json, logging
# Path resolves the static and template folders relative to this module.
from pathlib import Path
# Rius instruments API handlers and optionally exports execution traces.
import rius
# PostgresSaver persists graph state so conversations and approval interrupts can resume.
from langgraph.checkpoint.postgres import PostgresSaver
# Command resumes a paused LangGraph workflow with a human approval decision.
from langgraph.types import Command
# FastAPI defines the app; HTTPException returns intentional HTTP error responses; Request supplies request context.
from fastapi import FastAPI, HTTPException, Request
# StaticFiles serves the browser application's CSS and JavaScript assets.
from fastapi.staticfiles import StaticFiles
# Jinja2Templates renders the HTML page returned by the home route.
from fastapi.templating import Jinja2Templates
# Pydantic validates and documents incoming API request bodies.
from pydantic import BaseModel, Field
# Shared settings provide database, tracing, and knowledge-index configuration.
from app.config import settings
# Database operations initialize storage and manage conversation, event, policy, and fact records.
from app.db import init, connect, message, event, policies, history, save_fact, facts
# Guardrail validation rejects requests that must not enter the support workflow.
from app.services.guardrails import validate
# Fact extraction identifies explicit information worth remembering from user messages.
from app.services.facts import extract_facts
# Memory functions seed policies and persist facts in semantic storage.
from app.services.memory import seed_policies, upsert_fact, index
# build creates the LangGraph workflow; its response nodes reach the LLM helper on demand.
from app.agents.workflow import build


# Anchor asset paths to app/ so the server can start from any working directory.
BASE = Path(__file__).parent
# Instantiate the ASGI application with a recognizable title for API documentation.
app = FastAPI(title='Enterprise Multi-Agent Support')
# Expose browser assets under /static for use by the rendered customer interface.
app.mount('/static', StaticFiles(directory=BASE/'static'), name='static')
# Configure the template directory used to render the HTML interface.
templates = Jinja2Templates(directory=BASE/'templates')
# Hold the compiled graph after startup has initialized its required dependencies.
workflow = None
# Keep the Postgres checkpointer context open for the application's lifetime.
_checkpoint_context = None


# Run dependency initialization before accepting requests.
@app.on_event('startup')
# Initialize persistence, tracing, graph execution, and knowledge-base content.
def startup():
    # Startup assigns the shared graph and checkpointer context used by route handlers.
    global workflow, _checkpoint_context
    # Refuse to start without durable storage because chat state depends on Postgres.
    if not settings.database_url: raise RuntimeError('DATABASE_URL is required')
    # Ensure database tables and related structures exist before serving requests.
    init()
    # Enable request/workflow tracing only when an API key has been configured.
    if settings.rius_api_key:
        # Configure the tracing service with the selected service name and content policy.
        rius.init(api_key=settings.rius_api_key, service_name=settings.rius_service_name,
                  # Honor configuration that controls whether trace content is captured.
                  capture_content=settings.rius_capture_content)
    # Create a connection-managed checkpointer for persistent graph state.
    _checkpoint_context = PostgresSaver.from_conn_string(settings.database_url)
    # Enter the context now and retain its resource until application shutdown.
    checkpointer = _checkpoint_context.__enter__()
    # Create any checkpoint tables required by the LangGraph Postgres integration.
    checkpointer.setup()
    # Build the graph and attach durable state; graph construction itself does not call the LLM.
    # The model is created lazily by chat_model() on the first response and then reused from its cache.
    workflow = build(checkpointer)
    # Fail startup loudly if Pinecone/Bedrock ingestion cannot initialize.
    # Seed the semantic knowledge index from the policies stored in the database.
    result = seed_policies(policies())
    # Record the seed result as a system event for operational inspection.
    event('system', 'knowledge_seeded', result)

# Run cleanup after the application stops accepting requests.
@app.on_event('shutdown')
# Release the long-lived database/checkpointer context opened during startup.
def shutdown():
    # Guard against shutdown occurring before startup created the checkpointer context.
    if _checkpoint_context is not None: _checkpoint_context.__exit__(None,None,None)

# Define the validated JSON body accepted by the chat endpoint.
class ChatRequest(BaseModel):
    # Require a non-empty question and cap its size to bound processing and model input.
    question: str = Field(min_length=1, max_length=2000)
    # Allow clients to continue an existing conversation; omission starts a new one.
    thread_id: str | None = None

# Define the request payload used to answer a pending human approval.
class ApprovalRequest(BaseModel):
    # Identify which saved conversation and interrupted workflow should be resumed.
    thread_id: str
    # Carry the reviewer's explicit approval or rejection decision.
    approved: bool

# Convert the saved graph state into the public status-and-answer response shape.
def view(thread_id):
    # Load persisted state for the conversation identified by this thread ID.
    state = workflow.get_state({'configurable': {'thread_id': thread_id}})
    # Expose an approval interrupt so the client can ask a human to review it.
    if state.interrupts:
        # Return the interrupt payload, which contains the pending request details.
        return {'thread_id':thread_id,'status':'approval_required','approval':state.interrupts[0].value}
    # Otherwise return the generated answer, with a fallback if state has no answer.
    return {'thread_id':thread_id,'status':'completed',
            # Keep the response usable even if an answer was not populated in graph state.
            'answer':state.values.get('answer','No response available.')}

# Bind the root URL to the browser-based support interface.
@app.get('/')
# Render the template and provide FastAPI's request context to Jinja.
def home(request: Request): return templates.TemplateResponse(request, 'index.html', {})

# Publish the endpoint that accepts a customer message and runs the support workflow.
@app.post('/api/chat')
# Capture tracing details for each chat invocation when instrumentation is enabled.
@rius.observe
# Process one chat message and return either an answer or an approval request.
def chat(req: ChatRequest):
    # Continue the supplied conversation or generate a unique ID for a new conversation.
    thread = req.thread_id or str(uuid.uuid4())
    # Existing threads must be checked before accepting another turn.
    if req.thread_id:
        # Read the saved graph state to detect an unresolved human-review interrupt.
        old = workflow.get_state({'configurable': {'thread_id': thread}})
        # Prevent further chat turns from bypassing the required approval decision.
        if old.interrupts:
            # Return conflict status because the conversation must be resumed via approval.
            raise HTTPException(409,'Resolve pending human approval before sending another message.')
    # Validate user input before extracting facts or invoking any model-backed processing.
    try:
        # Reject disallowed or malformed requests according to configured guardrails.
        validate(req.question)
    # Guardrail failures are expected client outcomes, not server-side workflow errors.
    except ValueError as e:
        # Store a blocked event to support audit and troubleshooting.
        event(thread,'guardrail_blocked',{'reason':str(e)})
        # Return a generic refusal without exposing internal guardrail details.
        return {'thread_id':thread,'status':'completed','answer':'I cannot help with that request.'}
    # Run persistence and graph operations together so unexpected failures are reported.
    try:
        # Explicit facts are persisted in Postgres and Pinecone. Do not swallow vector errors.
        # Extract user-stated details so later turns can reuse relevant conversation facts.
        extracted = extract_facts(req.question)
        # Store every extracted fact in both durable records and semantic memory.
        for key,value in extracted.items():
            # Upsert the vector representation so semantic retrieval can find the fact.
            upsert_fact(thread,key,value)
            # Save the structured fact for deterministic lookup within this thread.
            save_fact(thread,key,value)
        # Save the raw user turn before graph execution so conversation history is complete.
        message(thread,'user',req.question)
        # Invoke the graph with the question and its thread-scoped checkpoint configuration.
        workflow.invoke({'question':req.question,'thread_id':thread},
                        # The configurable thread ID isolates and persists this run's state.
                        config={'configurable':{'thread_id':thread}})
        # Convert completed or interrupted graph state into the API's response format.
        result = view(thread)
        # Persist an assistant turn only when a final answer exists; interrupts await review.
        if result['status']=='completed': message(thread,'assistant',result['answer'])
        # Return the answer or approval details to the client.
        return result
    # Report unexpected persistence, retrieval, or graph errors as server failures.
    except Exception as e:
        # Preserve the traceback in server logs for diagnosis.
        logging.getLogger(__name__).exception('Chat workflow failed')
        # Store a bounded error detail in the thread event stream for operational visibility.
        event(thread,'error',{'error_type':type(e).__name__,'message':str(e)[:300]})
        # Avoid returning internal exception details directly to the chat client.
        raise HTTPException(500,'Workflow failed; inspect server logs and /api/events/{thread_id}.')


# Publish the endpoint that resumes a workflow paused for human review.
@app.post('/api/approve')
# Trace approval processing consistently with other workflow operations.
@rius.observe
# Apply the review decision to the saved workflow and return its resulting status.
def approve(req: ApprovalRequest):
    # Load the interrupted state associated with the conversation being reviewed.
    state = workflow.get_state({'configurable':{'thread_id':req.thread_id}})
    # Reject approvals that do not correspond to a currently pending interrupt.
    if not state.interrupts: raise HTTPException(409,'No pending approval for this case')
    # Resume the saved graph by supplying the reviewer's boolean decision.
    try:
        # LangGraph continues execution from the interrupt using this resume payload.
        workflow.invoke(Command(resume={'approved':req.approved}),
                        # Reuse the same thread ID so the saved checkpoint is continued.
                        config={'configurable':{'thread_id':req.thread_id}})
    # Surface workflow failures as server errors while retaining diagnostic logs.
    except Exception:
        # Record the full failure in server logs rather than exposing it in the API response.
        logging.getLogger(__name__).exception('Approval workflow failed')
        # Return a stable error message to the reviewer-facing client.
        raise HTTPException(500,'Approval failed; inspect server logs.')
    # Read the resumed graph result, whether it completed or remains interrupted.
    result = view(req.thread_id)
    # Save the assistant's final response to history only after completion.
    if result['status']=='completed': message(req.thread_id,'assistant',result['answer'])
    # Return the new graph status and any final answer.
    return result


# Expose recorded workflow events for investigating a particular conversation.
@app.get('/api/events/{thread_id}')
# Query one thread's events in chronological order.
def events(thread_id: str):
    # Acquire a managed database connection for the read-only event query.
    with connect() as c:
        # Filter by thread ID and order by creation time for a useful event timeline.
        rows=c.execute('SELECT kind,detail,created_at FROM events WHERE thread_id=%s ORDER BY created_at',(thread_id,)).fetchall()
    # Serialize database timestamps as ISO strings for JSON compatibility.
    return [{'kind':r['kind'],'detail':r['detail'],'created_at':r['created_at'].isoformat()} for r in rows]

# Provide a lightweight endpoint for checking app initialization and index configuration.
@app.get('/api/health')
# Report whether the graph is ready and which semantic-memory index is configured.
def health():
    # This endpoint is a basic readiness signal plus metadata for the active memory setup.
    return {'ok':workflow is not None,'index':settings.pinecone_index,'semantic_memory_namespace':'customer-memory'}

# Expose policy metadata without returning full policy text.
@app.get('/api/knowledge')
# List the known policy document IDs and titles and identify their retrieval source.
def knowledge():
    # Keep the response small while allowing clients to inspect indexed knowledge coverage.
    return {'documents':[{'id':d['id'],'title':d['title']} for d in policies()], 'source':'pinecone'}

# Expose stored order summaries for the local demonstration interface.
@app.get('/api/orders')
# Return a compact list of orders and their current refund state.
def orders():
    # Local teaching dashboard only: protect this endpoint before internet deployment.
    # Read the fields needed by the dashboard without loading unrelated order data.
    with connect() as c:
        # Order rows by ID so the demonstration list is deterministic.
        rows=c.execute('SELECT id,status,amount,refunded FROM orders ORDER BY id').fetchall()
    # Convert database numeric values into JSON-friendly floats.
    return {'orders':[dict(r,amount=float(r['amount'])) for r in rows]}

# Expose earlier messages for rendering a conversation transcript.
@app.get('/api/history/{thread_id}')
# Delegate retrieval and serialization to the shared history database helper.
def conversation_history(thread_id: str): return history(thread_id)

# Expose the structured facts remembered for a particular conversation.
@app.get('/api/memory/{thread_id}')
# Return both thread-scoped facts and the semantic-memory location metadata.
def memory_info(thread_id: str):
    # Never expose this unauthenticated in public deployments.
    # Include the configured index and namespace so development tools can identify storage.
    return {'thread_id':thread_id,'facts':facts(thread_id),
            # Namespace isolates customer memories from unrelated indexed content.
            'namespace':'customer-memory','index':settings.pinecone_index}

# Expose refund request records for a particular conversation.
@app.get('/api/refund-requests/{thread_id}')
# Return refund status details so the reviewer or demonstration UI can inspect outcomes.
def refund_requests(thread_id: str):
    # Development-only: do not expose this endpoint without authentication.
    # Use a managed connection to ensure it is released after the query.
    with connect() as c:
        # Retrieve the identifiers, decisions, amounts, and timestamps needed for review.
        rows=c.execute('SELECT id,order_id,decision,amount,created_at,decided_at FROM refund_requests WHERE thread_id=%s ORDER BY created_at DESC',(thread_id,)).fetchall()
    # Convert UUIDs, numeric amounts, and timestamps to JSON-compatible values.
    return [{'id':str(r['id']),'order_id':r['order_id'],'decision':r['decision'],'amount':float(r['amount']),'created_at':r['created_at'].isoformat(),'decided_at':r['decided_at'].isoformat() if r['decided_at'] else None} for r in rows]