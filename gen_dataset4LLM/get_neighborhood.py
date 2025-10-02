import json
from collections import defaultdict


with open('/home/wenbin.guo/SS4LLM/predict/FB15k-237/train2id.txt') as f:
    triples = [list(map(int, line.split())) for line in f.read().splitlines()[1:]]

one_hop = defaultdict(list)

for e1, e2, _ in triples:
    one_hop[e1].append(e2)   # e1 -> e2

with open('/home/wenbin.guo/SS4LLM/predict/FB15k-237/test2id.txt') as f:
    triples = [list(map(int, line.split())) for line in f.read().splitlines()[1:]]

for e1, e2, _ in triples:
    one_hop[e1].append(e2)   # e1 -> e2

with open('/home/wenbin.guo/SS4LLM/predict/FB15k-237/valid2id.txt') as f:
    triples = [list(map(int, line.split())) for line in f.read().splitlines()[1:]]

for e1, e2, _ in triples:
    one_hop[e1].append(e2)   # e1 -> e2

# key -> str
one_hop_str = {str(k): v for k, v in one_hop.items()}

out_file = '/home/wenbin.guo/SS4LLM/predict/FB15k-237/one_hop.json'
with open(out_file, 'w', encoding='utf-8') as f:
    json.dump(one_hop_str, f, ensure_ascii=False, indent=2)

print(f'One hop neighbor has been written to {out_file}, involving {len (one_hop)} entities in total.')