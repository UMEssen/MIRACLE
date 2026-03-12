import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from sentence_transformers import InputExample
from sklearn.model_selection import GroupShuffleSplit
from tqdm.auto import tqdm

load_dotenv()

dataset_path = os.environ.get('TRAIN_DATASET')
train_split = float(os.environ.get("TRAIN_TEST_SPLIT"))
patient_data_pickle = os.environ.get('METADATA_DF')
data_output_path = os.environ.get('DATA_OUTPUT_PATH')


df = pd.read_csv(filepath_or_buffer="dataset_with_questions.csv")
print("Dataset loaded")

if os.path.isfile(patient_data_pickle):
    patient_data_df = pd.read_pickle(patient_data_pickle)
    print('Patient dataset loaded')
    
# Merge df with patient_data_df on the key "report_id"
data = df.merge(patient_data_df, on='report_id')
print("Merged data with patient data")

# Convert the pandas dataframe to a Huggingface dataset 
data = Dataset.from_pandas(data)

# function for filtering unwanted/dirty rows
def row_condition(row):
    return row['Chunk'] and row['Query'] \
        and len(row['Chunk']) > 20 and len(row['Query']) > 10 \
        and len(row['Query']) <= 512 and len(row['Chunk']) <= 512 \
        and (
            row["Query"].startswith("1.")
            or row["Query"].startswith("2.")
            or row["Query"].startswith("3.")
            or row["Query"].startswith("4.")
            or row["Query"].startswith("5.")
        ) \
        and row["Query"].endswith("?")

# Filter the rows
data = data.filter(lambda row: row_condition(row), num_proc=16)
print("Filtered data")

# Add prefix to the "Chunk" and "Query" columns
def add_prefix(row):
    row['Chunk'] = 'passage: ' + row['Chunk']
    row['Query'] = 'query: ' + row['Query'][3:].replace("Frage: ", "")
    return row

#data = [add_prefix(row) for row in data]
data = data.map(
    add_prefix, 
    #num_proc=16
)
print("Added prefixes to data")

data_df = pd.DataFrame(data)

# Define the splitter
group_split = GroupShuffleSplit(train_size=train_split, n_splits=1, random_state=42)
# Get the indices for the train and test sets
train_indices, test_indices = next(group_split.split(data_df, groups=data_df['patient_id']))

# Convert the train and test sets back to lists of dictionaries
train_data = [data[int(i)] for i in train_indices]
test_data = [data[int(i)] for i in test_indices]

# Store the datasets in a dictionary
data = {'train': train_data, 'test': test_data}

directory = Path(data_output_path)
filename = 'dataset_preprocessed.pkl'

# Create the directory if it doesn't exist
directory.mkdir(parents=True, exist_ok=True)
# Store the dataset
with open(directory / filename, 'wb') as f:
    pickle.dump(data, f)