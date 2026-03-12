import os
import json
import pandas as pd
from dotenv import load_dotenv
from evaluate import load
from pathlib import Path
import numpy as np
from bleurt import score

load_dotenv()


json_path = "/path/to/json/files/"

json_file = json_path + "json_file.json"
filename = "result"

output_path= Path(json_path)

# Load JSON file as a list
with open(json_file, 'r') as file:
    data = json.load(file)
# Skip the first element
data = data[1:]

# Convert the remaining elements to a pandas DataFrame
df = pd.DataFrame(data)

bertscore = load("bertscore")

bertscore_results = bertscore.compute(predictions=df["answer"], references=df["ground_truth_answer"], model_type="bert-base-multilingual-cased")
# build average scores for precision, recall, and f1
avg_precision = np.mean(bertscore_results["precision"])
avg_recall = np.mean(bertscore_results["recall"])
avg_f1 = np.mean(bertscore_results["f1"])

rouge = load("rouge")
rouge_results = rouge.compute(predictions=df["answer"], references=df["ground_truth_answer"], use_stemmer=False)
r1 = np.mean(rouge_results["rouge1"])
r2 = np.mean(rouge_results["rouge2"])
rl = np.mean(rouge_results["rougeL"])

bleurt = score.BleurtScorer("BLEURT-20")
bleurt_results = bleurt.score(references=df["ground_truth_answer"], candidates=df["answer"])
bleurt_score = np.mean(bleurt_results)
bleurt = None

clinicalbleurt = score.BleurtScorer("ClinicalBLEURT")
clinicalbleurt_results = clinicalbleurt.score(references=df["ground_truth_answer"], candidates=df["answer"])
clinicalbleurt_score = np.mean(clinicalbleurt_results)

filename_base = filename + ".csv"

#save average scores to a file
with open(output_path / filename_base, "w") as file:
    file.write(f"BERTScore_Average_Precision: {avg_precision}\n")
    file.write(f"BERTScore_Average_Recall: {avg_recall}\n")
    file.write(f"BERTScore_Average_F1: {avg_f1}\n")
    file.write(f"ROUGE-1_Average: {r1}\n")
    file.write(f"ROUGE-2_Average: {r2}\n")
    file.write(f"ROUGE-L_Average: {rl}\n")
    file.write(f"BLEURT_Average: {bleurt_score}\n")
    file.write(f"ClinicalBLEURT_Average: {clinicalbleurt_score}\n")
    file.write("\n")