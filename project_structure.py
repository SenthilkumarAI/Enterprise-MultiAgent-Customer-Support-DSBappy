from pathlib import Path

# 2 ways to create Root Director
# 1st Method : 
ROOT_DIR = Path(__file__).parent
print(ROOT_DIR)

# 2nd Method :
ROOT_DIR = ROOT_DIR.cwd()
print(ROOT_DIR)

DIRECTORIES = [
    "app",
    "app/agents",
    "app/services",
    "app/static",
    "app/templates",
    "data",
    "rails",  # NemoGuardrails folder
]


FILES = [
    ".env",
    "app/agents/workflow.py",
    "app/config.py",
    "app/db.py",
    "app/main.py",
    "app/services/aws_client.py",
    "app/services/facts.py",
    "app/services/guardrails.py",
    "app/services/llm.py",
    "app/services/memory.py",
    "app/static/app.js",
    "app/static/style.css",
    "app/templates/index.html",
    "app/__init__.py",
    "data/orders.json",
    "data/policies.json",
    "rails/config.yml",
    "rails/rails.co",
]



def main():
    created_dirs = 0
    created_files = 0
    existing_files = 0

    for relative_dir in DIRECTORIES:
        folder = ROOT_DIR / relative_dir
        if not folder.exists():
            folder.mkdir(parents=True, exist_ok=True)
            created_dirs += 1

    for relative_file in FILES:
        file_path = ROOT_DIR / relative_file
        file_path.parent.mkdir(parents=True, exist_ok=True)

        if file_path.exists():
            existing_files += 1
            continue

        file_path.touch()
        created_files += 1

    print("\nProject structure created in the CURRENT folder.")
    print(f"Root: {ROOT_DIR.resolve()}")
    print(f"New folders: {created_dirs}")
    print(f"New empty files: {created_files}")
    print(f"Existing files left unchanged: {existing_files}")
    print("\nNo extra enterprise_multi_agent folder was created.")
    print("Empty placeholders do not contain the original project code.")
    print("If .env was newly created, add your credentials manually.")




if __name__ == "__main__":
    main()