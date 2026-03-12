#!/usr/bin/env python3
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEndpointEmbeddings
from langchain_community.llms import VLLMOpenAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from rerankers import Reranker
from langchain_core.documents import Document
import os
import json
from langchain_postgres.vectorstores import PGVector
from datetime import datetime
import pandas as pd
from pathlib import Path

now = datetime.now()
dt_string = now.strftime("%d-%m-%Y_%H:%M:%S")
load_dotenv()

persist_directory = os.environ.get('PERSIST_DIRECTORY')
text_splitter = os.environ.get('TEXT_SPLITTER')
model_type = os.environ.get('MODEL_TYPE')
endpoint_url=os.environ.get('ENDPOINT_URL')
model_path = os.environ.get('MODEL_PATH')
model_n_ctx = int(os.environ.get('MODEL_N_CTX'))
model_n_batch = int(os.environ.get('MODEL_N_BATCH', 8))
target_source_chunks = int(os.environ.get('TARGET_SOURCE_CHUNKS', 4))
output_folder = "/raid/work/kamarzideh/projects/miracle/eval/rag/patient-filtered/qwen/"
chunk_size = os.environ.get('CHUNK_SIZE')
chunk_overlap = os.environ.get('CHUNK_OVERLAP')
dataset_path = os.environ.get('TRAIN_DATASET')
train_split = float(os.environ.get("TRAIN_TEST_SPLIT"))
patient_data_pickle = os.environ.get('METADATA_DF')
output_path = os.environ.get('DATA_OUTPUT_PATH')

# Fine-tuned model configurations
embeddings_model_name = os.environ.get('EMBEDDINGS_MODEL_NAME')
connection = os.environ.get('CONNECTION_STRING')
filename = os.environ.get('FILENAME')
model_url = os.environ.get('MODEL_URL')

metadata = {
    "llm": "SauerkrautLM-SOLAR-Instruct",
    "embedding_model": embeddings_model_name,
    "text_splitter": "RecursiveTextSplitter",
    "context_length": model_n_ctx,
    "translated_chunks": "False",
    "target_chunks": target_source_chunks,
    "chunk_size": chunk_size,
    "chunk_overlap": chunk_overlap,
}

# Function to save data to JSON file
def save_data(question, answer, gt_answer, documents, index, metadata):
    new_entry = {
        "id": index,
        "question": question,
        "answer": answer,
        "ground_truth_answer": gt_answer,
        "documents": documents
    }

    file_path = (
        output_folder + '/'
        + filename
        + dt_string
        + ".json"
    )
    
    # Check if the file exists
    if os.path.exists(file_path):
        # Open the file in append mode
        with open(file_path, 'r+') as file:
            # Move the pointer to the end of the file
            file.seek(0, os.SEEK_END)
            # Check if the file is empty
            if file.tell() == 0:
                # Write the opening bracket for the JSON array
                file.write('[\n')
            else:
                # Move the pointer to the last character
                file.seek(file.tell() - 1, os.SEEK_SET)
                # Read the last character
                last_char = file.read(1)
                # If the last character is ']', replace it with ',\n' to append the new entry
                if last_char == ']':
                    file.seek(file.tell() - 1, os.SEEK_SET)
                    file.write(',\n')
                else:
                    file.write('\n')
            # Write the new entry
            json.dump(new_entry, file, indent=4)
            # Write the closing bracket for the JSON array
            file.write('\n]')
    else:
        # Create a new file and write the opening bracket for the JSON array
        with open(file_path, 'w') as file:
            file.write('[\n')
            json.dump(metadata, file, indent=4)
            file.write(',\n')
            json.dump(new_entry, file, indent=4)
            file.write('\n]')

def reranking(query, docs):
    doc_contents = [doc[0].page_content for doc in docs]
    metadatas = [doc[0].metadata for doc in docs]
    ranker = Reranker(model_name="castorini/rank_zephyr_7b_v1_full", lang="de", model_type="llm-layerwise")
    results = ranker.rank(query=query, docs=doc_contents, metadata=metadatas)
    docs = []
    for entry in results:
        if type(entry) == tuple and type(entry[1]) != float and entry[1] != None:
            docs.append(
                Document(
                    page_content=entry[1].text,
                    metadata=entry[1].metadata,
                )
            )
        elif type(entry) == tuple:
            continue    
        else:
            docs.append(
                Document(
                    page_content=entry.document.text,
                    metadata=entry.document.metadata,
                )
            )
    
def main():
    directory = Path(output_path) / "annotation_dataset"
    filename = 'annotated_dataset.xlsx'

    #filename = 'document_questions_curation_Lena.xlsx'

    data = pd.read_excel(
        directory / filename,
        header=1
    )
    
    # iterate over data and create new dataset consisting of "Fragen" and "Chunks" columns
    test_data = []
    for index, row in data.iterrows():
        # check if the "Fragen" column starts with a number or "Antwort:"
        if not pd.isnull(row["Query"]) and row["Query"].startswith("Antwort:"):
            # if the "Fragen" column starts with "Antwort:", build pairs of question and answers by setting the "Fragen" column to the previous row and the current "Fragen" column to the "Antwort" column
            # set the "Fragen" column of the new dataframe to the previous row
            test_data.append(['query: ' + data.loc[index-1]["Query"][3:].replace("Frage: ", ""), row["Query"], "passage: " +row["Chunk"]])
    
    data = pd.DataFrame(test_data, columns=["Fragen", "Antwort", "Chunks"])
    
    encode_kwargs = {'normalize_embeddings': True}
    embeddings = HuggingFaceEndpointEmbeddings(
        model=model_url
    )
    db = PGVector(
        embeddings=embeddings,
        collection_name="documents",
        connection=connection,
        use_jsonb=True,
        pre_delete_collection=False,
    )
    

    llm = VLLMOpenAI(
        openai_api_base=endpoint_url,
        openai_api_key="-",
        model="model_name",
        max_tokens=model_n_ctx,
    )
    
    dict = {}
    for index, row in data.iterrows():
        query = row["Fragen"]
        gt_answer = row["Antwort"]
        #patient_id = row["patient_id"]
        prompt_template_german = """Beantworte die folgende Frage anhand des mitgelieferten Kontextes.
        Wenn der Kontext die Antwort nicht enthält, sage einfach, dass du die Antwort nicht weißt, versuche nicht, eine Antwort zu erfinden.

        Frage: {question}

        Kontext: {context}
        Antwort: """
        prompt_template_english = """Answer the following question using the context provided.
        If the context doesn't contain the answer, just say that you don't know the answer, don't try to make up an answer.

        Question: {question}

        Context: {context}
        Answer: """
        PROMPT = PromptTemplate(
            template=prompt_template_german, input_variables=["context", "question"]
        )
        docs_with_score = db.similarity_search_with_score(
            "query: "+query,
            k=target_source_chunks,
        )
        
        docs = [doc for doc in docs_with_score]
        doc_page_contens = [doc[0] for doc in docs_with_score]
        chain = load_qa_chain(llm=llm, chain_type="stuff", prompt=PROMPT)
        answer = chain({"input_documents": doc_page_contens, "question": query})
        
        # Print the relevant sources used for the answer
        doclist = []
        for document in docs:
            dict = {"document_content": document[0].page_content, "metadata": document[0].metadata, "score": document[1]}
            doclist.append(dict)
        # build pandas dataframe out of the list of dictionaries, questions, answers and metadata
        df = pd.DataFrame(doclist)
        save_data(question=query, answer=answer['output_text'], gt_answer=gt_answer, documents=doclist, index=index, metadata=metadata)

if __name__ == "__main__":
    main()