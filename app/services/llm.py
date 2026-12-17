from functools import lru_cache
from langchain_aws import ChatBedrock
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import settings
from app.services.aws_client import bedrock_runtime_client

# Cache one model instance: repeated calls reuse it; without this, each call rebuilds it.
# lru -> least recently used cache; maxsize=1 means only one instance is cached. If you want to cache multiple models, increase maxsize.

# @lru_cache (Least Recently Used cache) ensures the ChatBedrock client is initialized only once and reused on every future call, acting as a clean, lazy singleton pattern.

# Why it is used here

# 1. Avoids expensive re-initialization: Creating a ChatBedrock instance and establishing its underlying AWS Boto3 client connection involves overhead (reading config, validating credentials, setting up HTTP connection pools). Without @lru_cache, every API request or agent step calling chat_model() would rebuild the object from scratch.
# 2. Lazy loading (better than a global variable): Instead of initializing model = ChatBedrock(...) at the top of the file—which runs immediately when Python imports the module and can slow down startup or break unit tests—@lru_cache delays creation until chat_model() is actually called for the first time.
# 3. Saves memory with maxsize=1: Because chat_model() takes no arguments, there is only one possible return value. Setting maxsize=1 tells Python to store just that single instance in memory rather than allocating space for the default 128 cache slots.

# How it works step-by-step

# • 1st call to chat_model(): Python executes the function body, creates the ChatBedrock object, stores it in memory, and returns it.
# • 2nd, 3rd, and 100th calls: Python skips the function body entirely and immediately returns the saved ChatBedrock instance from memory.


@lru_cache(maxsize=1)
def chat_model():
    return ChatBedrock(model_id=settings.bedrock_chat_model, client=bedrock_runtime_client(),
                       region_name=settings.aws_region, model_kwargs={'temperature': 0})

def respond(system, question):
    output = chat_model().invoke([SystemMessage(content=system), HumanMessage(content=question)]).content
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return ' '.join(x.get('text', '') for x in output if isinstance(x, dict)).strip()
    return str(output)
