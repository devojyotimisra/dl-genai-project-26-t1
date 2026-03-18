import kagglehub
from dotenv import load_dotenv
import shutil
import os

load_dotenv()

kagglehub.login()
destination = os.getenv('DATA_DIR')
os.makedirs(destination, exist_ok=True)
path = kagglehub.model_download(os.getenv('MODEL_1_PATH'))
shutil.move(path, os.path.join(destination, os.getenv('MODEL_1_PATH').split('/')[-2]))
path = kagglehub.model_download(os.getenv('MODEL_2_PATH'))
shutil.move(path, os.path.join(destination, os.getenv('MODEL_2_PATH').split('/')[-2]))
path = kagglehub.model_download(os.getenv('MODEL_3_PATH'))
shutil.move(path, os.path.join(destination, os.getenv('MODEL_3_PATH').split('/')[-2]))
