from huggingface_hub import HfApi

REPO = "LiuYi15/annual-report-copilot"
api = HfApi()

api.upload_folder(
    folder_path=".",
    repo_id=REPO,
    repo_type="space",
    ignore_patterns=[
        "venv/*",
        ".env",
        "*/.env",
        "data/*",
        "storage_backup/*",
        "ledger/*",
        "eval/*",
        "tests/*",
        ".git/*",
        ".github/*",
        "*__pycache__/*",
        "README.md",
        "space_README.md",
        "upload_space.py",
    ],
)

api.upload_file(
    path_or_fileobj="space_README.md",
    path_in_repo="README.md",
    repo_id=REPO,
    repo_type="space",
)
print("Upload complete")