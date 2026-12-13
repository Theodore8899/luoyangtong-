"""洛阳通 v0 单文件版 — 解决上次文件传不进 Kaggle / 粘贴损坏的问题。

用法：把这一个文件的内容粘进 Kaggle notebook 的一个单元格运行即可，
不需要再单独上传 train_qa.jsonl / eval_questions.txt。
数据以 gzip+base64(纯 ASCII) 内嵌，运行前先校验 sha256，粘贴损坏会立刻报错，
不会带着坏数据白耗 GPU 额度。本地自测：LUOYANGTONG_EXTRACT_ONLY=1 python3 本文件
只解包校验、不训练。跑完务必 Stop Session，不绑卡、不花钱。
"""
import base64, gzip, hashlib, os

_EMBEDDED = {
    'train_qa.jsonl': ('d26706b8f22e320c4ea23d4898113721df946a202c6ae69207b0754a8eb249e4', (
        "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"
        "vehzUwAA"
    )),
    'eval_questions.txt': ('aca7f4e75200531a190424edced6584240ef863bd647bc35c7b8e3c24fbd7d7e', (
        "H4sIAAAAAAACA2WQ3VLCMBCF73nqFlR+Sx0HgdrGjphAAUurRWlTKw9jNj9XvoJJM4MX3mWzZ8/5dvkxVMsC7iaSnOEwlLnLlxl4"
        "LiuHPELgY9Vrfj5j+89KJOqSVWN5yuT7SXQr3eoAnQHeqkXCSspqh1UDmMYcEfD3MAhsy+jUV6BfIi7ELhYPV+Ct5MBT3WfAG9aE"
        "BkGHREO4Loyat2CMUr7YsnJ08ZZrF+YI8JG/4laXrm3KRcFHIzusAQR5tAt0RNCo7Qtk9M9ptReb3JRlCmGjGfh9IMgcaNoOzBJr"
        "IzOkcWWW8nzGp4n0blnpqKezBlMk/Xa6HRXuAEdmp/+nII2IxsaP0YnqTzS4cheAnD9FVtkcM19TjQv+m+p7etEWow4gSgDPIcq1"
        "4nIWuAk0BviE9wo4fLSEyMD8AgYHsdrSAQAA"
    )),
}

def _extract():
    for name, (sha, b64) in _EMBEDDED.items():
        data = gzip.decompress(base64.b64decode(b64))
        assert hashlib.sha256(data).hexdigest() == sha, f"{name} 校验失败，粘贴已损坏，请重新粘贴整个文件"
        with open(name, "wb") as f:
            f.write(data)
        print(f"{name}: {len(data)} bytes, sha256 OK")

_extract()
if os.environ.get("LUOYANGTONG_EXTRACT_ONLY") == "1":
    raise SystemExit(0)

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
