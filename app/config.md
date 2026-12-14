 - Use pydantic-settings when you need to manage, load, and validate application configuration from environment variables or .env files—especially when building APIs (like in FastAPI) where you need to securely handle database URLs, API keys, and debug flags.

 - Note that the exact import name for the configuration dictionary is SettingsConfigDict (not SystemConfigDict).

## When to use pydantic-settings

 - **Instead of manual os.getenv() calls:** It automatically converts string environment variables into proper Python types (e.g., turning "True" into a boolean True, or "5432" into an integer 5432).
 - **Fail-fast validation:** If a required secret (like a Gemini API key or Neon PostgreSQL URL) is missing or formatted incorrectly, your app crashes immediately at startup with a clear error message rather than failing later at runtime.
 - **Environment separation:** Easily swap between local .env files during development and system environment variables in production.

## When to import BaseSettings vs. SettingsConfigDict

|**Import** |	**Purpose** |**When you need it**|
|:----------|:--------------|:-------------------|
|BaseSettings |	The base class you inherit from to define your configuration schema.	 |Always, whenever you create a settings class.
|SettingsConfigDict |	A typed dictionary used to customize how BaseSettings loads data. |	Whenever you use a .env file, want to ignore extra environment variables, or need variable prefixes (like APP_DB_URL). |


## Practical Example


```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    aws_access_key_id: str = ''
    aws_secret_access_key: str = ''
    aws_session_token: str = ''
    aws_region: str = 'us-east-1'
    
    bedrock_chat_model: str = 'amazon.nova-lite-v1:0'
    bedrock_embed_model: str = 'amazon.titan-embed-text-v2:0'
    
    pinecone_api_key: str = ''
    pinecone_index: str = 'enterprise-multi-agent'
    pinecone_cloud: str = 'aws'
    pinecone_region: str = 'us-east-1'

    database_url: str = ''
    
    rius_api_key: str = ''
    rius_service_name: str = 'enterprise-multi-agent'
    rius_capture_content: bool = False

    enable_nemo: bool = True
    
    model_config =  SettingsConfigDict(env_file = '.env', extra='ignore')

settings = Settings()

```


## How to Test it 
```python
# Print a single variable one by one
print(settings.aws_access_key_id)
print(settings.aws_secret_access_key)

# Print as a standard Python dictionary
print(settings.model_dump)

# print nicely formatted JSON (great for debugging)
print(settings.model_dump_json(indent=2))
```
