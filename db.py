from sqlalchemy import create_engine
from langchain_community.utilities import SQLDatabase
from urllib.parse import quote_plus
import os
from dotenv import load_dotenv

load_dotenv()

password = quote_plus(os.getenv("DB_PASSWORD"))

engine = create_engine(
    f"mysql+pymysql://{os.getenv('DB_USER')}:{password}@{os.getenv('DB_HOST')}/{os.getenv('DB_NAME')}"
)

db = SQLDatabase(
    engine,
    schema=os.getenv("DB_NAME"),
    view_support=True
)