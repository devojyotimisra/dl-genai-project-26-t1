import kagglehub
from dotenv import load_dotenv
import shutil
import os

load_dotenv()

destination = os.getenv('DATA_DIR')
os.makedirs(destination, exist_ok=True)
kagglehub.login()
path = kagglehub.competition_download('jan-2026-dl-gen-ai-project')
shutil.move(path, destination)
