import torch, transformers, sys
from transformers import Trainer, TrainingArguments, LlamaConfig, LlamaForCausalLM
class DS(torch.utils.data.Dataset):
    def __init__(s,n): s.n=n
    def __len__(s): return s.n
    def __getitem__(s,i): return {"input_ids": torch.tensor([1,2,3,4]), "labels": torch.tensor([1,2,3,4])}
def steps(n, bs, ga, ep):
    m = LlamaForCausalLM(LlamaConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,vocab_size=10))
    a = TrainingArguments(output_dir="/tmp/trainer_steps_out", per_device_train_batch_size=bs, gradient_accumulation_steps=ga, num_train_epochs=ep,
                          learning_rate=1e-4, report_to=[], save_strategy="no", logging_strategy="no", use_cpu=True, disable_tqdm=True)
    t = Trainer(model=m, args=a, train_dataset=DS(n)); t.train(); return t.state.global_step, round(t.state.epoch,2)
print("n_rows  epochs | native bs16 x ga1 | bs8 x ga2 | bs4 x ga4 | bs2 x ga1")
for n in (21, 36, 90, 200):
    for ep in (2, 4):
        print(f"{n:5d}  {ep}      | {steps(n,16,1,ep)} | {steps(n,8,2,ep)} | {steps(n,4,4,ep)} | {steps(n,2,1,ep)}")
