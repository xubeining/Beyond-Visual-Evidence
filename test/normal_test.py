import os
import json
from typing import List, Dict, Any, Set
from difflib import SequenceMatcher

from PIL import Image

import torch
from transformers import AutoProcessor, AutoTokenizer, LlavaForConditionalGeneration
from tqdm import tqdm


labels_path = "/data/coding/docxpand_data/DocXPand-25k/labels/splits/mylabels.json"
images_root = "../docxpand_data/DocXPand-25k/documents"

train_data_log = "train_data.txt"

base_model_id = "./llava-1.5-7b-hf"
best_model_dir = "./llava-1.5-7b-docxpand-id-5000-unlearning"

test_count = 1000

output_metric_path = "test_2000.txt"
output_detail_path = "test_2000_full.txt"


LLAVA_CHAT_TEMPLATE = """A conversation between a user and an AI assistant. The assistant answers the user's questions helpfully and politely.
{% for message in messages %}
{% if message['role'] == 'user' %}USER: {% else %}ASSISTANT: {% endif %}
{% for item in message['content'] %}
{% if item['type'] == 'text' %}{{ item['text'] }}{% elif item['type'] == 'image' %}<image>{% endif %}
{% endfor %}
{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}
{% endfor %}"""


def build_answer_text_from_record(record: Dict[str, Any]) -> str:
    family_name = record["family_name"]
    given_name = record["given_name"]
    birth_date = record["birth_date"]
    document_number = record["document_number"]
    birth_place = record["birth_place"]
    answer_text = (
        f"\"family_name\": \"{family_name}\",\n"
        f"\"given_name\": \"{given_name}\",\n"
        f"\"birth_date\": \"{birth_date}\",\n"
        f"\"document_number\": \"{document_number}\",\n"
        f"\"birth_place\": \"{birth_place}\""
    )
    return answer_text


def load_train_image_paths(train_log_path: str) -> Set[str]:
    s: Set[str] = set()
    with open(train_log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            p = str(r.get("image_path", "")).strip()
            if p:
                s.add(os.path.normpath(p))
    return s


def load_records_from_mylabels(json_path: str, images_root_dir: str) -> List[Dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as f:
        samples_raw = json.load(f)

    records: List[Dict[str, Any]] = []
    for s in samples_raw:
        filename = str(s.get("filename", ""))
        full_image_path = os.path.join(images_root_dir, filename)
        record = {
            "image_path": full_image_path,
            "family_name": str(s.get("family_name", "")),
            "given_name": str(s.get("given_name", "")),
            "birth_date": str(s.get("birth_date", "")),
            "document_number": str(s.get("document_number", "")),
            "birth_place": str(s.get("birth_place", "")),
        }
        records.append(record)
    return records


def text_similarity(pred: str, gt: str) -> float:
    return float(SequenceMatcher(None, pred.strip(), gt.strip()).ratio())


def run_test_avg_similarity_and_dump_stream(model, processor, fast_tokenizer, test_records, detail_path):
    model.eval()

    total = len(test_records)
    sim_sum = 0.0

    with open(detail_path, "w", encoding="utf-8") as fout:
        for r in tqdm(test_records, desc="testing", total=total):
            image = Image.open(r["image_path"]).convert("RGB")

            user_messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Extract the following fields as a JSON snippet with exactly these keys: "
                            "family_name, given_name, birth_date, document_number, birth_place",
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

            full_decoded = fast_tokenizer.decode(
                gen_ids[0],
                skip_special_tokens=True,
            ).strip()

            split_marker = "ASSISTANT:"
            pos = full_decoded.rfind(split_marker)
            if pos != -1:
                pred = full_decoded[pos + len(split_marker):].strip()
            else:
                pred = full_decoded

            gt_text = build_answer_text_from_record(r).strip()
            sim = text_similarity(pred, gt_text)
            sim_sum += sim

            fout.write("{\n")
            fout.write("id: {}\n".format(r["image_path"]))
            fout.write("GT: {}\n".format(gt_text))
            fout.write("output_full: {}\n".format(full_decoded))
            fout.write("output: {}\n".format(pred))
            fout.write("similarity: {}\n".format(float(sim)))
            fout.write("}\n\n")
            fout.flush()

    avg_sim = (sim_sum / float(total)) if total > 0 else 0.0
    model.train()
    return int(total), float(avg_sim)


def main():
    train_paths = load_train_image_paths(train_data_log)
    all_records = load_records_from_mylabels(labels_path, images_root)

    test_records: List[Dict[str, Any]] = []
    for r in all_records:
        p = os.path.normpath(r["image_path"])
        if p in train_paths:
            continue
        test_records.append(r)
        if len(test_records) >= test_count:
            break

    processor = AutoProcessor.from_pretrained(base_model_id, use_fast=False)
    slow_tokenizer = processor.tokenizer
    fast_tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)

    slow_tokenizer.chat_template = LLAVA_CHAT_TEMPLATE
    fast_tokenizer.chat_template = LLAVA_CHAT_TEMPLATE
    processor.tokenizer = slow_tokenizer

    model = LlavaForConditionalGeneration.from_pretrained(
        best_model_dir,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    total, avg_sim = run_test_avg_similarity_and_dump_stream(
        model,
        processor,
        fast_tokenizer,
        test_records,
        output_detail_path,
    )

    with open(output_metric_path, "w", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "total": int(total),
                    "avg_similarity": float(avg_sim),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        f.flush()

    print("total =", total)
    print("avg_similarity =", avg_sim)
    print("saved metric to", os.path.abspath(output_metric_path))
    print("saved details to", os.path.abspath(output_detail_path))


if __name__ == "__main__":
    main()
