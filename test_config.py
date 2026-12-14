from app.config import settings

# Print a single variable one by one
print(settings.aws_access_key_id)
print(settings.aws_secret_access_key)

# Print as a standard Python dictionary
print(settings.model_dump)

# print nicely formatted JSON (great for debugging)
print(settings.model_dump_json(indent=2))