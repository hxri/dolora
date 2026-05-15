from datasets import load_dataset


ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes "
    "the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)

ALPACA_TEMPLATE_NO_INPUT = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)


def format_alpaca(example):
    if example.get("input", "").strip():
        text = ALPACA_TEMPLATE.format(**example)
    else:
        text = ALPACA_TEMPLATE_NO_INPUT.format(**example)
    return {"text": text}


def get_training_data(dataset_name, tokenizer, max_seq_length, seed=42, split_ratio=0.9):
    ds = load_dataset(dataset_name, split="train")
    ds = ds.map(format_alpaca, remove_columns=ds.column_names)

    def tokenize(example):
        tokens = tokenizer(
            example["text"],
            truncation=True,
            max_length=max_seq_length,
            padding="max_length",
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    ds = ds.map(tokenize, remove_columns=["text"])
    ds = ds.shuffle(seed=seed)
    split = ds.train_test_split(test_size=1 - split_ratio, seed=seed)
    return split["train"], split["test"]


def get_shard(dataset, shard_idx, num_shards, seed=42):
    shuffled = dataset.shuffle(seed=seed + shard_idx)
    shard_size = len(shuffled) // num_shards
    start = shard_idx * shard_size
    end = start + shard_size
    return shuffled.select(range(start, end))
