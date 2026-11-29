from pathlib import Path
import shutil


project_root = Path(__file__).resolve().parent
source = project_root / "static" / "css" / "style.css"
destination = project_root / "public" / "static" / "css" / "style.css"

destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(source, destination)
print(f"Copied {source} to {destination}")
