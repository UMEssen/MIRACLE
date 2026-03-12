import os
import pandas as pd
import random
from datetime import datetime
from datasets import Dataset
from dotenv import load_dotenv
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer, losses
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.training_args import BatchSamplers
from sentence_transformers.evaluation import BinaryClassificationEvaluator
from pathlib import Path
import wandb

load_dotenv()
    
data_pickle = os.environ.get('DATA_PICKLE_PATH')
username = os.environ.get('USERNAME')
model_name = os.environ.get('TRAIN_MODEL')
timestamp = datetime.now()
dt_string = str(timestamp.strftime("%d-%m-%Y_%H-%M-%S"))
output_path = f"OUTPUT_PATH/{dt_string}"
batch_size = int(os.environ.get('BATCH_SIZE'))
max_seq_length = int(os.environ.get('MAX_SEQ_LENGTH'))
epochs = int(os.environ.get('EPOCHS'))
data_output_path = os.environ.get('DATA_OUTPUT_PATH')
directory = Path(data_output_path)

def main():
    wandb.login()
    
    wandb.init(project="miracle-training-project", entity=username, name=model_name+"_"+dt_string)


    model = SentenceTransformer(
        model_name
    )

    dataset = pd.read_pickle(data_pickle)

    random.seed(42)
    random.shuffle(dataset["train"])
    random.shuffle(dataset["test"])

    train_dataset = Dataset.from_list(dataset["train"]).select_columns(["Query", "Chunk"])
    test_dataset = Dataset.from_list(dataset["test"]).select_columns(["Query", "Chunk"])

    loss = losses.CachedMultipleNegativesRankingLoss(
        model,
        mini_batch_size=32,
    )

    args = SentenceTransformerTrainingArguments(
        output_dir=output_path,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=3,
        logging_steps=1,
        run_name=model_name+"_"+dt_string,
        report_to="wandb",
    )
 
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        loss=loss,
    )

    trainer.train()

    wandb.finish()
    model.save_pretrained(output_path)

if __name__ == "__main__":
    main()