import os
from pathlib import Path

def create_project_template():
    """
    Creates a standardized project directory template for a data science project
    directly in the current working directory (no root folder).
    """
    print("Creating project directory template in the current folder...")

    # Define the directory structure as a list of paths
    dirs_to_create = [
        "dags",
        "data/raw",
        "data/processed",
        "data/external",
        "models",
        "notebooks",
        "scripts",
        "services"
    ]
    
    # Define files to create
    files_to_create = {
        ".env": "",
        ".gitignore": "# Git ignores\n.env\n__pycache__/\ndata/\nmodels/\n\n# IDE files\n.ipynb_checkpoints/\n.vscode/\n\n",
        "requirements.txt": "",
        "docker-compose.yml": "# This will be populated later",
        "README.md": (
            "# Project Template\n\n"
            "An end-to-end AI-Powered System.\n\n"
            "## Project Structure\n"
            "- `dags/`: Apache Airflow DAGs for workflow orchestration.\n"
            "- `data/`: Raw, processed, and external data.\n"
            "- `models/`: Trained machine learning models.\n"
            "- `notebooks/`: Jupyter notebooks for exploratory data analysis.\n"
            "- `scripts/`: Standalone utility scripts.\n"
            "- `services/`: FastAPI servers for model serving.\n"
            "- `requirements.txt`: Python package dependencies.\n"
            "- `docker-compose.yml`: Docker configuration for the system.\n"
        ),
        "services/__init__.py": "", 
        "dags/__init__.py": "",      
    }

    # Create all subdirectories
    for dir_path in dirs_to_create:
        full_path = Path(dir_path)
        try:
            full_path.mkdir(parents=True, exist_ok=True)
            print(f"Created directory: {full_path}")
        except OSError as e:
            print(f"Error creating directory '{full_path}': {e}")

    # Create all files
    for file_path, content in files_to_create.items():
        full_file_path = Path(file_path)
        try:
            with open(full_file_path, "w") as f:
                f.write(content)
            print(f"Created file: {full_file_path}")
        except OSError as e:
            print(f"Error creating file '{full_file_path}': {e}")
    
    print("\nProject template created successfully!")

if __name__ == "__main__":
    create_project_template()
