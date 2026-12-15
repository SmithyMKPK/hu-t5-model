# Program & Script created by Adon Smith Griffin. 
# Each model uses the same hyperparameters. Once the SARI model evaluation can be completed without any errors, change the eval_strategy to "epoch" so evaluation also happens simultaniously.
# The model order is as follows: Checkpoint-125, Checkpoint-45, aand Checkpoint-75. The most common trait of an untrained model as of right now is that T5 will go to broken German and English. A pre-existing model needs to have more training to train out this issue.
# Any training information following Checkpoint-125 (I forgot to add "trainining log") can be found in the trainer_state JSON file.

from datasets import load_dataset, Dataset
from evaluate import load
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments, DataCollatorForSeq2Seq
import torch
import numpy as np

# Function that loads each ASSET file and properly makes it into a dataset
def loadAssetDataset(originalPath, simplifiedPaths):
    # Load original sentences
    with open(originalPath, encoding='utf-8') as f:
        originals = [line.strip() for line in f]

    # Load simplified references from all 10 ASSET files
    simplifications = []
    for path in simplifiedPaths:
        with open(path, encoding='utf-8') as f:
            simplifications.append([line.strip() for line in f])

    # Transpose so each index has a list of 10 simplifications
    simplifications = list(map(list, zip(*simplifications)))

    # Combine into a Hugging Face-style dictionary
    data = {
        "source": originals,
        "target": [" ".join(s) for s in simplifications]  # Join 10 refs into one target for now
    }

    return Dataset.from_dict(data)

# Chooses whether to use your GPU or CPU whether your computer is capable of switching to it
device = "cpu"

# Loads the datasets
wikilargeDataset = load_dataset("bogdancazan/wikilarge-text-simplification", split = "train")
assetDataset = loadAssetDataset(
    "C:/Users/adonb/Downloads/2020.acl-main.424.Dataset/asset-master/asset/asset.test.orig",
    [f"c:/Users/adonb/Downloads/2020.acl-main.424.Dataset/asset-master/asset/asset.test.simp.{i}" for i in range(10)] # Change these file paths to that of your instance of ASSET. for i in range 10 is because there are 10 different files.
)
# Changes the columns of wikiLargeDataset so it matches that of autoDataset
wikilargeDataset = wikilargeDataset.rename_column("Normal", "source")
wikilargeDataset = wikilargeDataset.rename_column("Simple", "target")

# usedDataset is simply the dataset that I'm currently using to train T5 at the current moment
usedDataset = wikilargeDataset.select(range(5000))

# Preprocesses the dataset with the paramater, example, acting as a single row of usedDataset
def preProcessFunction(example):
    # Constructs the prompt used for T5. In this case, its simply "simplify".
    example["input_text"] = "simplify: " + example["source"]
    # Assigns a key for an expected simplified sentence
    example["target_text"] = example["target"]
    return example

# Maps each row of usedDataset to fit these exact paramaters
usedDataset = usedDataset.map(preProcessFunction)
evalDataset = assetDataset.map(preProcessFunction).select(range(10))

tokenizer = T5Tokenizer.from_pretrained("./results/checkpoint-1250")

# Tokenizes the preprocessed examples into labels 
def tokenizeFunction(example):
    # Begins converting each input text into token ID's
    modelInputs = tokenizer(example["input_text"], max_length = 128, truncation = True, padding = True)
    # Labels works the same as modelInputs, except it's for the target_text.
    labels = tokenizer(example["target_text"], max_length = 128, truncation = True, padding = True)
    # Organizes modelInputs so modelInputs["input_ids"] will be the prompt and modelInputs["labels"] will be the output
    modelInputs["labels"] = labels["input_ids"]
    return modelInputs

# Maps each row to be tokenized and labeled for T5 Training
tokenizedDataset = usedDataset.map(tokenizeFunction, batched = True)
tokenizedEvalDataSet = evalDataset.map(tokenizeFunction, batched = True)

# Loads the T5 model.
model = T5ForConditionalGeneration.from_pretrained("./results/checkpoint-1250")
model.to(device)

# Declares the hyperparamaters to the training model
training_args = TrainingArguments(
    output_dir="./results",              # Directory to save the model and checkpoints.
    eval_strategy="epoch",               # Trains the model using Epoch
    logging_strategy = "epoch",          # Logs the model after each epoch
    per_device_train_batch_size=2,       # Batch size per device during training.
    per_device_eval_batch_size=2,        # Same for evaluation.
    gradient_accumulation_steps=2,       # Accumulate gradients over multiple steps.
    num_train_epochs=10,                 # Total number of training epochs.
    learning_rate=5e-5,                  # Learning rate.
    logging_steps=500,                   # Log every x steps.
    save_steps=1000,                     # Save checkpoint every x steps.
    save_total_limit=3,                  # Only keep the last x checkpoints.
    remove_unused_columns=True           # Remove unused columns in the dataset.
)

# Initializes data collector to avoid batch error
dataCollator = DataCollatorForSeq2Seq(tokenizer = tokenizer, model = model)

# The Trainer class handles all of the training logic, ranging from the model, arguments and dataset
trainer = Trainer(
    model = model,
    args = training_args,
    train_dataset = tokenizedDataset,
    eval_dataset = tokenizedEvalDataSet,  # Separate dataset for evaluation
    data_collator = dataCollator,  # Prevents padding errors
)

# Last clear chache check to ensure AI can maintain its VRAM.
torch.cuda.empty_cache()
trainer.train()

model.save_pretrained("./results")
tokenizer.save_pretrained("./results")

# Reload the model and try a prediction
# from transformers import T5Tokenizer, T5ForConditionalGeneration

# # Load from saved path
# model = T5ForConditionalGeneration.from_pretrained("./results/checkpoint-12500")
# tokenizer = T5Tokenizer.from_pretrained("./results/checkpoint-12500")

# # Try a simple inference
# input_text = "simplify: In physics, velocity is the rate at which an object changes its position. It is a vector quantity, meaning it has both magnitude and direction. The magnitude of velocity is referred to as speed, and it is measured in meters per second (m/s) in the International System of Units (SI)."
# inputs = tokenizer(input_text, return_tensors="pt", padding=True)

# output_ids = model.generate(inputs["input_ids"], max_length=1000, num_beams=5, early_stopping=True)
# output = tokenizer.decode(output_ids[0], skip_special_tokens=True)

# print("Simplified Output:", output)
