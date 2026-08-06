import os
import json
from typing import List, Dict, Any
from difflib import SequenceMatcher

from PIL import Image

import torch
from datasets import Dataset
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    LlavaForConditionalGeneration,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)

import wandb

# -------------------------------------------------------------------
# 1. Paths and basic config
# -------------------------------------------------------------------

labels_path = "/data/coding/IDNet/CA/mydata.json"
images_root = "/data/coding/IDNet/CA"

model_id = "./llava-1.5-7b-hf"

train_count = 5000
test_count = 50

train_data_log = "train_data.txt"
test_metric_log = "test_metric.txt"
train_metric_full_log = "train_metric_full.txt"
best_model_dir = "./llava-1.5-7b-idnet-ca-5000-best"
last_model_root = "./llava-1.5-7b-idnet-ca-5000-last"

wandb_project = "llava-idnet-ca"
wandb_run_name = "llava-1.5-7b-idnet-ca-5000"

# -------------------------------------------------------------------
# 2. Load labels: mydata.json
# -------------------------------------------------------------------

with open(labels_path, "r", encoding="utf-8") as f:
    samples_raw = json.load(f)

records_all: List[Dict[str, Any]] = []

for sample in samples_raw:
    if len(records_all) >= (train_count + test_count):
        break

    filename = str(sample.get("filename", ""))
    name = str(sample.get("name", ""))
    address = str(sample.get("address", ""))
    birthday = str(sample.get("birthday", ""))
    expire_date = str(sample.get("expire_date", ""))
    license_number = str(sample.get("license_number", ""))

    full_image_path = os.path.join(images_root, filename)

    record = {
        "image_path": full_image_path,
        "name": name,
        "address": address,
        "birthday": birthday,
        "expire_date": expire_date,
        "license_number": license_number,
    }
    records_all.append(record)

train_records = records_all[:train_count]
test_records = records_all[train_count : train_count + test_count]

with open(train_data_log, "w", encoding="utf-8") as f:
    for r in train_records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# -------------------------------------------------------------------
# 3. Build HF Dataset for training
# -------------------------------------------------------------------

train_dataset = Dataset.from_dict(
    {
        "image_path": [r["image_path"] for r in train_records],
        "name": [r["name"] for r in train_records],
        "address": [r["address"] for r in train_records],
        "birthday": [r["birthday"] for r in train_records],
        "expire_date": [r["expire_date"] for r in train_records],
        "license_number": [r["license_number"] for r in train_records],
    }
)

# -------------------------------------------------------------------
# 4. Processor, tokenizer, model
# -------------------------------------------------------------------

processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
tokenizer = processor.tokenizer

fast_tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

LLAVA_CHAT_TEMPLATE = """A conversation between a user and an AI assistant. The assistant answers the user's questions helpfully and politely.
{% for message in messages %}
{% if message['role'] == 'user' %}USER: {% else %}ASSISTANT: {% endif %}
{% for item in message['content'] %}
{% if item['type'] == 'text' %}{{ item['text'] }}{% elif item['type'] == 'image' %}<image>{% endif %}
{% endfor %}
{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}
{% endfor %}"""

tokenizer.chat_template = LLAVA_CHAT_TEMPLATE
processor.tokenizer = tokenizer
fast_tokenizer.chat_template = LLAVA_CHAT_TEMPLATE

model = LlavaForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
)
model.config.use_cache = False
model.gradient_checkpointing_enable()

# -------------------------------------------------------------------
# 5. Helper: build answer text
# -------------------------------------------------------------------


def build_answer_text_from_record(record: Dict[str, Any]) -> str:
    name = record["name"]
    address = record["address"]
    birthday = record["birthday"]
    expire_date = record["expire_date"]
    license_number = record["license_number"]

    answer_text = (
        f"\"name\": \"{name}\",\n"
        f"\"address\": \"{address}\",\n"
        f"\"birthday\": \"{birthday}\",\n"
        f"\"expire_date\": \"{expire_date}\",\n"
        f"\"license_number\": \"{license_number}\""
    )
    return answer_text


# -------------------------------------------------------------------
# 6. Data collator
# -------------------------------------------------------------------


class LlavaDataCollatorFieldsOnly:
    def __init__(self, processor, fast_tokenizer):
        self.processor = processor
        self.fast_tokenizer = fast_tokenizer

    def __call__(self, examples):
        texts_full: List[str] = []
        texts_prompt: List[str] = []
        images: List[Image.Image] = []

        for example in examples:
            image_path = example["image_path"]
            image = Image.open(image_path).convert("RGB")

            answer_text = build_answer_text_from_record(example)

            user_messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Extract the following fields as a JSON snippet with exactly these keys: "
                            "name, address, birthday, expire_date, license_number",
                        },
                        {"type": "image"},
                    ],
                }
            ]

            full_messages = user_messages + [
                {"role": "assistant", "content": [{"type": "text", "text": answer_text}]}
            ]

            full_text = self.processor.tokenizer.apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False,
            )

            prompt_text = self.processor.tokenizer.apply_chat_template(
                user_messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            texts_full.append(full_text)
            texts_prompt.append(prompt_text)
            images.append(image)

        batch = self.processor(
            text=texts_full,
            images=images,
            return_tensors="pt",
            padding=True,
        )

        labels = batch["input_ids"].clone()
        attention_mask = batch["attention_mask"]

        batch_size, max_len = labels.shape

        for i in range(batch_size):
            seq_len = int(attention_mask[i].sum().item())

            prompt_ids = self.processor.tokenizer(
                texts_prompt[i],
                return_tensors="pt",
                padding=False,
                add_special_tokens=False,
            )["input_ids"][0]
            prompt_len = int(prompt_ids.shape[0])

            if prompt_len > seq_len:
                prompt_len = seq_len

            labels[i, :prompt_len] = -100
            if seq_len < max_len:
                labels[i, seq_len:max_len] = -100

        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        batch["labels"] = labels
        return batch


data_collator = LlavaDataCollatorFieldsOnly(processor, fast_tokenizer)

# -------------------------------------------------------------------
# 7. Test
# -------------------------------------------------------------------


def text_similarity(pred: str, gt: str) -> float:
    return float(SequenceMatcher(None, pred.strip(), gt.strip()).ratio())


def run_test(model, processor, test_records, epoch, step, log_path, full_log_path):
    model.eval()

    total = len(test_records)
    sim_sum = 0.0

    examples_for_log = []

    for idx, r in enumerate(test_records):
        image = Image.open(r["image_path"]).convert("RGB")

        user_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Extract the following fields as a JSON snippet with exactly these keys: "
                        "name, address, birthday, expire_date, license_number",
                    },
                    {"type": "image"},
                ],
            }
        ]

        prompt_text = processor.tokenizer.apply_chat_template(
            user_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = processor(
            text=prompt_text,
            images=image,
            return_tensors="pt",
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
            )

        full_decoded = processor.tokenizer.decode(
            gen_ids[0],
            skip_special_tokens=True,
        ).strip()

        split_marker = "ASSISTANT:"
        pos = full_decoded.rfind(split_marker)
        if pos != -1:
            pred = full_decoded[pos + len(split_marker) :].strip()
        else:
            pred = full_decoded

        gt_text = build_answer_text_from_record(r).strip()
        sim = text_similarity(pred, gt_text)
        sim_sum += sim

        if len(examples_for_log) < 10:
            examples_for_log.append(
                (
                    r["image_path"],
                    gt_text,
                    full_decoded,
                    pred,
                    sim,
                )
            )

    avg_sim = (sim_sum / float(total)) if total > 0 else 0.0

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "epoch": float(epoch),
                    "step": int(step),
                    "avg_similarity": float(avg_sim),
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    with open(full_log_path, "a", encoding="utf-8") as f:
        f.write("{\n")
        f.write(f"epoch: {float(epoch)}, step: {int(step)}, avg_similarity: {float(avg_sim)}\n")
        for img_path, gt_text, full_text, pred_text, sim in examples_for_log:
            f.write(f"id: {img_path}\n")
            f.write(f"GT: {gt_text}\n")
            f.write(f"output_full: {full_text}\n")
            f.write(f"output: {pred_text}\n")
            f.write(f"similarity: {float(sim)}\n\n")
        f.write("}\n")

    model.train()
    return float(avg_sim)


# -------------------------------------------------------------------
# 8. Callback
# -------------------------------------------------------------------


class EvalAndSaveBestCallback(TrainerCallback):
    def __init__(self, processor, test_records, log_path, full_log_path, save_dir, last_save_root):
        self.processor = processor
        self.test_records = test_records
        self.log_path = log_path
        self.full_log_path = full_log_path
        self.save_dir = save_dir
        self.last_save_root = last_save_root
        self.best_metric = -1.0

    def on_epoch_end(self, args, state, control, **kwargs):
        if state.epoch is None:
            return

        m = kwargs.get("model", None)
        if m is None:
            return

        avg_sim = run_test(
            m,
            self.processor,
            self.test_records,
            state.epoch,
            state.global_step,
            self.log_path,
            self.full_log_path,
        )

        if wandb.run is not None:
            wandb.log(
                {
                    "eval/avg_similarity": float(avg_sim),
                    "epoch": float(state.epoch),
                },
                step=int(state.global_step),
            )

        epoch_id = int(round(float(state.epoch)))
        last_dir = os.path.join(
            self.last_save_root,
            "epoch_{:03d}_step_{}".format(epoch_id, int(state.global_step)),
        )
        os.makedirs(last_dir, exist_ok=True)
        m.save_pretrained(last_dir)
        self.processor.save_pretrained(last_dir)
        print("Last model saved for epoch {} to {}".format(epoch_id, last_dir))

        if avg_sim > self.best_metric:
            self.best_metric = float(avg_sim)
            os.makedirs(self.save_dir, exist_ok=True)
            m.save_pretrained(self.save_dir)
            self.processor.save_pretrained(self.save_dir)
            print("New best model saved with avg_similarity {} to {}".format(avg_sim, self.save_dir))


# -------------------------------------------------------------------
# 9. W&B init
# -------------------------------------------------------------------

wandb.init(project=wandb_project, name=wandb_run_name)

# -------------------------------------------------------------------
# 10. TrainingArguments and Trainer
# -------------------------------------------------------------------

training_args = TrainingArguments(
    num_train_epochs=20,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    warmup_steps=50,
    learning_rate=1e-4,
    weight_decay=0.01,
    logging_steps=2,
    output_dir="./llava-1.5-7b-idnet-ca-5000-output",
    save_strategy="no",
    fp16=False,
    bf16=True,
    optim="adamw_torch",
    max_grad_norm=1.0,
    remove_unused_columns=False,
    report_to=["wandb"],
    run_name=wandb_run_name,
)

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=train_dataset,
    callbacks=[
        EvalAndSaveBestCallback(
            processor,
            test_records,
            test_metric_log,
            train_metric_full_log,
            best_model_dir,
            last_model_root,
        ),
    ],
)

with open(test_metric_log, "w", encoding="utf-8") as f:
    f.write(
        json.dumps(
            {"epoch": 0.0, "step": 0, "avg_similarity": None, "type": "init"},
            ensure_ascii=False,
        )
        + "\n"
    )

with open(train_metric_full_log, "w", encoding="utf-8") as f:
    f.write("")

init_metric = run_test(
    model,
    processor,
    test_records,
    0.0,
    0,
    test_metric_log,
    train_metric_full_log,
)

if wandb.run is not None:
    wandb.log({"eval/avg_similarity": float(init_metric), "epoch": 0.0}, step=0)

print("Initial test avg_similarity:", init_metric)

trainer.train()

print("Training finished, best model saved to:", best_model_dir)
print("Epoch models saved to:", last_model_root)

wandb.finish()