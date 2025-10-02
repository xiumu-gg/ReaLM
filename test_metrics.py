import re
import json
import pathlib
import torch
import transformers
from torch import nn
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
from modelscope import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


def process_dataset(file_path, split_flag="Please generate quantized representations of the top-1 potential answer entities:"):
    """
    Process raw JSON data into {query, label} format
    """
    results = []

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for item in data:
        text = item if isinstance(item, str) else item.get("text", "")

        if split_flag in text:
            before, after = text.split(split_flag, 1)
            query = before + split_flag
            label = after.strip()
            results.append({
                "query": query,
                "label": label
            })

    return results


def load_model(base_model="Llama-3.2-NewTokens7", adapter_path="", lora=True):
    """
    Load model + optional LoRA adapter
    """
    # 1. Load base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map={"": 0}
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, pad_token="PAD")

    # 2. Load LoRA adapter
    if adapter_path != "":
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()  # Speed up + simplify inference

    # 3. Configure LoRA training (if further fine-tuning is needed)
    if lora:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=32,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.05,
            bias="none"
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model, tokenizer


def parse_quantized_results(text: str):
    """
    Extract [xxx] number sequences from text
    """
    results = []
    for line in text.splitlines():
        codes = re.findall(r"\[(\d+)\]", line)
        if codes:
            results.append([int(c) for c in codes])
    return results


def evaluate_all(data, model, tokenizer, ks=[1, 3, 10]):
    """
    Perform inference + evaluation on the entire dataset (with tqdm progress bar)
    """
    all_rr = []
    all_hits = {k: [] for k in ks}

    for idx, item in enumerate(tqdm(data, desc="Evaluating", unit="sample")):
        query, label_ref = item["query"], item["label"]

        # ---- Model Inference ----
        inputs = tokenizer(query, return_tensors="pt").to(model.device)
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=True,
            top_p=0.9,
            temperature=0.7
        )
        pred_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # ---- Parsing ----
        parsed_pred = parse_quantized_results(pred_text)
        parsed_label = parse_quantized_results(label_ref)

        if not parsed_pred or not parsed_label:
            continue

        # Assume there is only 1 true sequence
        true_seq = tuple(parsed_label[0])
        preds = [tuple(p) for p in parsed_pred]

        # Find ranking
        if true_seq in preds:
            rank = preds.index(true_seq) + 1
        else:
            rank = None

        rr = 1.0 / rank if rank is not None else 0.0
        all_rr.append(rr)

        for k in ks:
            all_hits[k].append(1 if rank is not None and rank <= k else 0)

    # ---- Summarize Results ----
    mrr = sum(all_rr) / len(all_rr) if all_rr else 0.0
    hits = {k: sum(all_hits[k]) / len(all_hits[k]) for k in ks}

    return {"MRR": mrr, **{f"Hits@{k}": v for k, v in hits.items()}}

if __name__ == "__main__":
    # 1. Process data
    dataset_path = "/home/wenbin.guo/SS4LLM/FB15k-237.json"
    data = process_dataset(dataset_path)
    print(f"Processed {len(data)} data points")
    print("Example data:", data[0])

    # 2. Load model
    model, tokenizer = load_model(
        base_model="Llama-3.2-NewTokens7",
        adapter_path="",
        lora=False
    )

    # 3. Evaluate on the entire dataset
    results = evaluate_all(data, model, tokenizer)

    print("\n===== Final Evaluation Metrics =====")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")