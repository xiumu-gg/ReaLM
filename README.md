🧠 ReaLM: Bridging Knowledge Graph Embeddings and Large Language Models via Residual Vector Quantization

📝 Abstract

Large Language Models (LLMs) have recently emerged as a powerful paradigm for Knowledge Graph Completion (KGC), offering strong reasoning and generalization capabilities beyond traditional embedding-based approaches. However, existing LLM-based methods often struggle to fully exploit structured semantic representations, as the continuous embedding space of pretrained KG models is fundamentally misaligned with the discrete token space of LLMs. This discrepancy hinders effective semantic transfer and limits their performance.

To address this challenge, we propose ReaLM, a novel and effective framework that bridges the gap between KG embeddings and LLM tokenization through the mechanism of residual vector quantization. ReaLM discretizes pretrained KG embeddings into compact code sequences and integrates them as learnable tokens within the LLM vocabulary, enabling seamless fusion of symbolic and contextual knowledge. Furthermore, we incorporate ontology-guided class constraints to enforce semantic consistency, refining entity predictions based on class-level compatibility.

Extensive experiments on two widely used benchmark datasets demonstrate that ReaLM achieves state-of-the-art performance, confirming its effectiveness in aligning structured knowledge with large-scale language models.

![alt text](image.png)

🚀 How to Run

ReaLM consists of three main stages:

1️⃣ Knowledge Graph Embedding Training

Train a KG embedding model (e.g., RotatE) to obtain continuous representations.

> CUDA_VISIBLE_DEVICES=0 \
python -u KGE_model/run.py \
  --do_train --cuda --do_valid --do_test \
  --data_path data/FB15k-237 \
  --model RotatE \
  -n 256 -b 1024 -d 1000 -g 24.0 -a 1.0 -adv \
  -lr 0.0001 --max_steps 150000 \
  -save models/RotatE_FB15k_0 \
  --test_batch_size 16 -de

2️⃣ Quantized Code Generation

Convert continuous embeddings into discrete residual vector codes.

> python quantitative_code/get_code.py


This step produces quantized representations (code sequences) that will be integrated as new tokens into the LLM vocabulary.

3️⃣ LLM Fine-tuning (Two-Stage Training)
Stage 1: Token Embedding Fine-tuning

Fine-tune the newly introduced quantized code tokens to align them with the model’s existing embedding space.

> python finetuning_token.py

Stage 2: LoRA Fine-tuning for Structured Output

Perform LoRA-based fine-tuning to optimize the model’s reasoning and output structure on ontology-constrained datasets.

> python finetuning_LoRA.py

🧩 Key Features

Residual Vector Quantization for bridging KG and LLM spaces

Ontology-Guided Constraints for semantic consistency

LoRA Fine-tuning for efficient adaptation without full model updates

End-to-End Integration across KG embedding, quantization, and LLM adaptation