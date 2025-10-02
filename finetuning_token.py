import json, pathlib, torch
from datasets import Dataset
from modelscope import AutoModelForCausalLM, AutoTokenizer
import transformers
from accelerate import dispatch_model, infer_auto_device_map
from accelerate.utils import get_balanced_memory
from collections import defaultdict
from torch import nn

def expand_vocab_size(model, new_vocab_size, old_vocab_size):
    # 1. Old layer
    old_embed = model.model.embed_tokens
    old_lm_head = model.lm_head
    dtype = old_embed.weight.dtype
    hidden_size = old_embed.embedding_dim

    # 2. New layer
    new_embed = nn.Embedding(new_vocab_size, hidden_size).to(dtype)
    new_lm_head = nn.Linear(hidden_size, new_vocab_size, bias=False).to(dtype)

    # 3. Copy existing parameters
    with torch.no_grad():
        new_embed.weight[:old_vocab_size] = old_embed.weight
        new_embed.weight[old_vocab_size:] = old_embed.weight.mean(dim=0, keepdim=True)
        new_lm_head.weight[:old_vocab_size] = old_lm_head.weight
        new_lm_head.weight[old_vocab_size:] = old_lm_head.weight.mean(dim=0, keepdim=True)

    # 4. Replace
    model.model.embed_tokens = new_embed
    model.lm_head = new_lm_head

    # 5. Device allocation
    max_memory = get_balanced_memory(
        model,
        no_split_module_classes=["LlamaDecoderLayer"],
        dtype=dtype,
    )
    device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        no_split_module_classes=["LlamaDecoderLayer"],
    )
    model = dispatch_model(model, device_map=device_map)
    model.config.vocab_size = new_vocab_size

    return model

# =============================
#   Model & Tokenizer Loading
# =============================
model_name = "Your LLM Path"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map={"": 0}
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# Add new words
need_add = ["[" + str(i) + "]" for i in range(1000)]
old_vocab_size = len(tokenizer)
tokenizer.add_tokens(need_add, special_tokens=True)
new_vocab_size = len(tokenizer)

# Expand embedding / lm_head
model = expand_vocab_size(model, new_vocab_size, old_vocab_size)

# =============================
#   Freeze & Unfreeze Logic
# =============================
# 1. Freeze all parameters
for _, param in model.named_parameters():
    param.requires_grad = False

# 2. Only unfreeze embedding & lm_head
model.model.embed_tokens.weight.requires_grad = True
model.lm_head.weight.requires_grad = True

# 3. Register hook to mask gradients of old words
def freeze_old_gradients(grad):
    grad[:old_vocab_size] = 0
    return grad

model.model.embed_tokens.weight.register_hook(freeze_old_gradients)
model.lm_head.weight.register_hook(freeze_old_gradients)

# =============================
#   Data Preparation
# =============================
prompts = json.loads(pathlib.Path("/home/wenbin.guo/SSQR4LLM/predict/FB15k-237.json").read_text(encoding='utf-8'))
print(prompts[1])

mapped_qa_dataset = Dataset.from_list([
    tokenizer(p, max_length=512, truncation=True, padding="max_length") for p in prompts
])

# =============================
#   Trainer Configuration
# =============================
trainer = transformers.Trainer(
    model=model,
    train_dataset=mapped_qa_dataset,
    args=transformers.TrainingArguments(
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        warmup_steps=100,
        max_steps=1000000,
        learning_rate=1e-3,
        fp16=False,
        bf16=True,
        logging_steps=1,
        output_dir='outputs',
        save_strategy="steps",
        save_steps=10000,
    ),
    data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False)
)

model.config.use_cache = False
trainer.train()

# =============================
#   Save Model & Tokenizer
# =============================
save_dir = "Llama-3.2-NewTokens6"
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)
print("Save successful!")