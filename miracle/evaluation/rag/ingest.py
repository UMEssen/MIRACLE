from pathlib import Path
from dotenv import load_dotenv
from datasets import Dataset
import os
import pandas as pd
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_postgres.vectorstores import PGVector
from langchain.docstore.document import Document
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from datetime import datetime
import random

load_dotenv()


embeddings_model_name = os.environ.get('EMBEDDINGS_MODEL_NAME')
connection = os.environ.get('CONNECTION_STRING')
model_url = os.environ.get('MODEL_URL')
output_path = os.environ.get('DATA_OUTPUT_PATH')

directory = Path(output_path) / "annotation_dataset"
filename = 'annotation_dataset.xlsx'

data = pd.read_excel(
    directory / filename,
    header=1
)

data.drop_duplicates(subset=['Chunk'], inplace=True)

embeddings = HuggingFaceEndpointEmbeddings(
    model=model_url
)

db = PGVector(
    embeddings=embeddings,
    collection_name="documents",
    connection=connection,
    use_jsonb=True,
    pre_delete_collection=True,
)

documents = []
# iterate over the dataset and insert the documents into the database
for index, row in data.iterrows():
    document = Document(
        page_content=row['Chunk'],
    )
    documents.append(document)
    if len(documents) == 32:
        db.add_documents(documents)
        documents = []
        
db.add_documents(documents)
print("Documents added to the database")
