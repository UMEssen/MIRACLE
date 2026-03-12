import os
import pandas as pd
import random
from datasets import Dataset


cached_file = "dataset_preprocessed.csv"
output_file = "irr.csv"

dataset = pd.read_pickle(cached_file)

random.seed(42)
# randomly shuffle the dataset
random.shuffle(dataset["train"])
random.shuffle(dataset["test"])

dataset["train"] = Dataset.from_list(dataset["train"])
dataset["test"] = Dataset.from_list(dataset["test"])

df = pd.DataFrame(dataset["test"])

# Identifying Duplicates
duplicate_fragen = df[df.duplicated(subset=['Query'], keep=False)]

# Extracting Rows with Duplicate "Fragen" 
result_df = df[df['Query'].isin(duplicate_fragen['Query'])]

# Order the "Fragen" column alphabetically
result_df = result_df.sort_values(by=['Query'], ascending=True)
result_df = result_df.reset_index(drop=True)

# Display the Resulting Dataframe
print(result_df)

result_df.to_csv(output_file, index=False)