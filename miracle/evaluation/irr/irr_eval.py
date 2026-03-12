import os
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import evaluation, SentenceTransformer
from BootstrapRetrievalEvaluator import BootstrapRetrievalEvaluator

load_dotenv()

batch_size = int(os.environ.get('BATCH_SIZE'))
model = os.environ.get('EMBEDDINGS_MODEL_NAME')
file_output_name = os.environ.get('FILE_OUTPUT_NAME')
irr_dataset = os.environ.get('IRR_DATASET')
output_path = os.environ.get('OUTPUT_PATH')

model = SentenceTransformer(model_name_or_path=model, trust_remote_code=True)
dataset = pd.read_csv(irr_dataset)

threshold = 50
# Filter the DataFrame
filtered_dataset = dataset[(dataset['Query'].str.len() < threshold) & (dataset["Query"].str.endswith("?"))]

# Get unique questions
unique_questions = dataset['Query'].unique()

# Create a dictionary with question ids and question values
question_dict = {i: question for i, question in enumerate(unique_questions, 1)}

# Create a reverse dictionary for mapping questions to ids
reverse_question_dict = {question: i for i, question in question_dict.items()}

# Deduplicate chunks based on both chunk content and diagnostic_report_id
unique_chunks = {}
for index, row in dataset.iterrows():
    chunk = row['Chunk']
    report_id = row['report_id']
    key = (chunk, report_id)
    if key not in unique_chunks:
        unique_chunks[key] = len(unique_chunks) + 1

chunk_dict = {v: k[0] for k, v in unique_chunks.items()}
reverse_chunk_dict = {k[0]: v for k, v in unique_chunks.items()}

# Update question_chunk_dict to use new chunk indices
question_chunk_dict = {}
for index, row in dataset.iterrows():
    question_id = reverse_question_dict[row['Query']]
    chunk_key = (row['Chunk'], row['report_id'])
    chunk_id = unique_chunks[chunk_key]
    
    if question_id not in question_chunk_dict:
        question_chunk_dict[question_id] = []
    
    if chunk_id not in question_chunk_dict[question_id]:
        question_chunk_dict[question_id].append(chunk_id)
        
evaluator = BootstrapRetrievalEvaluator(
    queries=question_dict,
    corpus=chunk_dict,
    relevant_docs=question_chunk_dict,
    show_progress_bar=True,
    batch_size=batch_size,
    write_csv=True,
    name=file_output_name,
)
evaluator(model, output_path=output_path)
pd.DataFrame(evaluator.raw_metrics).to_csv(os.path.join(output_path, f'{file_output_name}-raw-metrics.csv'), index=False)