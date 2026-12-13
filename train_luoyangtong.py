"""洛阳通 v0 — Kaggle T4 QLoRA 微调脚本（在 Kaggle notebook 里运行）

前提：李智昊已把每周 30 小时 T4 交给 Muse 自己玩（不绑卡、不花钱、跑完停会话）。
用法：把 train_qa.jsonl 与 eval_questions.txt 上传/粘贴到 Kaggle 工作目录，
      在 notebook 里 %run train_luoyangtong.py，或逐段复制单元格运行。
注意：73 条只是 v0 跑通链路的小数据，效果以风格/口径锚点为主，不要夸大。
跑完务必 Stop Session 并确认已停。
"""
import json, os, subprocess, sys

# 1) 依赖（Kaggle 需开启 Internet）
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "unsloth", "trl", "peft", "accelerate", "bitsandbytes", "datasets"])

import torch
from unsloth import FastLanguageModel
from datasets import Dataset
from trl import SFTTrainer, SFTConfig

MODEL = "Qwen/Qwen2.5-7B-Instruct"  # 4bit QLoRA，单卡 T4 16GB 可跑
DATA = "train_qa.jsonl"
EVAL = "eval_questions.txt"
OUT = "luoyangtong-lora-v0"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL, max_seq_length=1024, load_in_4bit=True, dtype=None)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0.0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=3407)

rows = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
assert rows and all("instruction" in r and "output" in r for r in rows), "train_qa.jsonl 格式不对"
print(f"训练条数: {len(rows)}")

def fmt(r):
    msgs = [{"role": "system", "content": "你是洛阳通，一个懂洛阳历史、吃食和方言的助手。争议问题讲清数法差异，不编造；洛阳主场但不拉踩西安。"},
            {"role": "user", "content": r["instruction"]},
            {"role": "assistant", "content": r["output"]}]
    return {"text": tokenizer.apply_chat_template(msgs, tokenize=False)}

ds = Dataset.from_list([fmt(r) for r in rows])

trainer = SFTTrainer(
    model=model, tokenizer=tokenizer, train_dataset=ds,
    args=SFTConfig(
        per_device_train_batch_size=2, gradient_accumulation_steps=4,
        warmup_steps=5, num_train_epochs=3, learning_rate=2e-4,
        logging_steps=5, optim="adamw_8bit", weight_decay=0.01,
        lr_scheduler_type="linear", seed=3407, output_dir="outputs",
        report_to="none", dataset_text_field="text", max_seq_length=1024))
trainer.train()

model.save_pretrained(OUT)
tokenizer.save_pretrained(OUT)
print(f"adapter 已保存到 {OUT}/，请下载后立刻 Stop Session")

# 2) 现场验收：用 eval_questions.txt 考一遍
FastLanguageModel.for_inference(model)
questions = [l.strip() for l in open(EVAL, encoding="utf-8") if l.strip()] \
    if os.path.exists(EVAL) else ["洛阳和西安谁是十三朝古都？"]
for q in questions:
    msgs = [{"role": "user", "content": q}]
    inputs = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
    out = model.generate(input_ids=inputs, max_new_tokens=256,
                         temperature=0.7, do_sample=True)
    print("\nQ:", q)
    print("A:", tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))
print("\n验收完成。提醒：立刻 Stop Session，确认会话已停，不绑卡、不花钱。")
