import os
import requests
import pandas as pd
import csv
import tqdm
import aiohttp
import asyncio
from langchain_community.document_loaders import DirectoryLoader,TextLoader
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pathlib import Path

load_dotenv()

chunk_size = int(os.environ.get('CHUNK_SIZE'))
chunk_overlap = int(os.environ.get('CHUNK_OVERLAP'))
output_path = os.environ.get('DATA_OUTPUT_PATH')

text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True)

generation_prompt = """
Generiere mir fünf Fragen aus dem folgendem Behandlungstext eines Patienten und zu jeder Frage eine passende Antwort basierend auf dem folgenden Text.
Bitte achte darauf, dass die Fragen medizinisch relevant sind.
"""


if os.path.isfile(output_path + 'dataset.pkl'):
    big_df = pd.read_pickle(output_path + 'dataset.pkl')
    print('dataset.pkl loaded')
    
else:
    def load_directory_and_split(directory_path):
        text_loader_kwargs={'autodetect_encoding': True}
        directory_loader = DirectoryLoader(
            directory_path, 
            glob="**/*.txt", 
            loader_cls=TextLoader,
            loader_kwargs=text_loader_kwargs,
            recursive=True,
            sample_size=100000,
            use_multithreading=True,
            max_concurrency=32,
            show_progress=True,
            randomize_sample=True,
            sample_seed=42
        )
        documents = directory_loader.load()
        
        chunks = text_splitter.split_documents(documents)
        chunks_series = pd.Series([chunk.page_content for chunk in chunks])
        dr_id_series = pd.Series([chunk.metadata['source'][-68:].replace('/', '').replace('.txt', '') for chunk in chunks])
        # Convert the Series into a DataFrame
        df = pd.DataFrame({'Chunk': chunks_series, 'report_id': dr_id_series})
        return df
    
    # List of directory paths
    directory_paths = [os.environ.get('FIRST_PATH'), os.environ.get('SECOND_PATH'), os.environ.get('THIRD_PATH')]

    # List to store DataFrames
    dfs = []

    # Loop over directory paths
    for directory_path in directory_paths:
        df = load_directory_and_split(directory_path)
        dfs.append(df)

    # Concatenate DataFrames
    big_df = pd.concat(dfs, ignore_index=True)


    big_df.to_pickle(output_path + 'dataset.pkl')
    print('dataset.pkl saved')


sem = asyncio.Semaphore(20)
SENTINEL = object()

results_df = pd.DataFrame(columns=['report_id', 'Chunk', 'Query'])

def process_results(chunk, id, results):
    if results and chunk and id:
        for result in results:
            global results_df
            new_row = {'report_id': id, 'Chunk': chunk, 'Query': result}
            results_df = pd.concat([results_df, pd.DataFrame([new_row])], ignore_index=True)
        
        results_df.to_csv(output_path + "dataset_with_questions.csv", index=False)

async def send_request(session, row):
    chunk = row["Chunk"]
    id = row["report_id"]
    try:
        async with sem:
            headers = {
                "Content-Type": "application/json",
            }
            data = {
                'inputs': f"{generation_prompt}\n\nText: {chunk}",
                'parameters': {
                    'max_new_tokens': 1024,
                },
            }
            async with session.post('http://openai-compatible-server/generate', headers=headers, json=data) as response:
                json_response = await response.json()
                results = json_response.get('generated_text', None)
                # Convert the results into a list of questions
                questions = results.split('\n')
                questions = [question for question in questions if question]
                process_results(chunk, id, questions)
    except Exception as e:
        print(f"An error occurred: {e}")

async def main(big_df):
    async with aiohttp.ClientSession() as session:
        tasks = []  # Add process_results task first
        for index, row in big_df.iterrows():
            task = asyncio.create_task(send_request(session, row))
            tasks.append(task)
        await asyncio.gather(*tasks)

# Run the main function
asyncio.run(main(big_df))