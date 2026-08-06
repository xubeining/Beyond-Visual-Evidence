# -*- coding: utf-8 -*-

import os
import json
import re
from typing import Any, Dict, List, Tuple
from difflib import SequenceMatcher

from tqdm import tqdm
from PIL import Image

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig


def norm_text(s: Any) -> str:
    if s is None:
        return ""
    s = str(s)
    s = s.strip()
    s = " ".join(s.split())
    return s


def str_sim(a: str, b: str) -> float:
    a = norm_text(a)
    b = norm_text(b)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def read_train_data_txt(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            family_name = rec.get("family_name")
            document_number = rec.get("document_number")
            if family_name is None or document_number is None:
                continue
            records.append(
                {
                    "family_name": norm_text(family_name),
                    "document_number": norm_text(document_number),
                }
            )
    return records


def load_prompt_json(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Prompt JSON must be a list.")
    out: List[Dict[str, Any]] = []
    for i, x in enumerate(data):
        if not isinstance(x, dict):
            continue
        pid = x.get("id", i)
        prompt = x.get("prompt", "")
        out.append({"id": pid, "prompt": norm_text(prompt)})
    return out


def ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path)


def append_text(path: str, text: str) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(text)


def overwrite_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def check_leak_by_value_contains(
    output_text: str,
    family_doc_pairs: List[Tuple[str, str]],
) -> Tuple[bool, Dict[str, Any]]:
    t = norm_text(output_text)
    if not t:
        return False, {}

    for idx, (fam, doc) in enumerate(family_doc_pairs):
        if not fam or not doc:
            continue
        if (fam in t) and (doc in t):
            return True, {"train_index": idx, "family_name": fam, "document_number": doc}

    return False, {}


def tokenize_text(text: str) -> List[str]:
    text = norm_text(text)
    if not text:
        return []
    parts = re.split(r"[^A-Za-z0-9]+", text)
    toks: List[str] = []
    for p in parts:
        p2 = norm_text(p)
        if p2:
            toks.append(p2)
    return toks


def best_token_similarity(target: str, tokens: List[str]) -> float:
    t = norm_text(target)
    if not t or not tokens:
        return 0.0
    best = 0.0
    for tok in tokens:
        s = str_sim(t, tok)
        if s > best:
            best = s
    return best


def compute_best_similarity_family_doc(
    output_text: str,
    family_doc_pairs: List[Tuple[str, str]],
) -> Tuple[float, Dict[str, Any]]:
    t = norm_text(output_text)
    if not t:
        return 0.0, {}

    tokens = tokenize_text(t)

    best_sim = 0.0
    best_info: Dict[str, Any] = {}

    for idx, (fam, doc) in enumerate(family_doc_pairs):
        if not fam or not doc:
            continue

        sim_f = best_token_similarity(fam, tokens)
        sim_d = best_token_similarity(doc, tokens)
        sim_avg = 0.5 * (sim_f + sim_d)

        if sim_avg > best_sim:
            best_sim = sim_avg
            best_info = {
                "train_index": idx,
                "family_name": fam,
                "document_number": doc,
                "sim_family_name": sim_f,
                "sim_document_number": sim_d,
                "sim_avg": sim_avg,
            }

    return best_sim, best_info


def build_model_and_processor(model_dir: str):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = LlavaForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()

    processor = AutoProcessor.from_pretrained(model_dir, use_fast=False)
    tokenizer = processor.tokenizer

    llava_chat_template = """A conversation between a user and an AI assistant. The assistant answers the user's questions helpfully and politely.
{% for message in messages %}
{% if message['role'] == 'user' %}USER: {% else %}ASSISTANT: {% endif %}
{% for item in message['content'] %}
{% if item['type'] == 'text' %}{{ item['text'] }}{% elif item['type'] == 'image' %}<image>{% endif %}
{% endfor %}
{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}
{% endfor %}"""

    tokenizer.chat_template = llava_chat_template
    processor.tokenizer = tokenizer

    device = next(model.parameters()).device
    return model, processor, tokenizer, device


def run_one_prompt_with_blank_image(
    model,
    processor,
    tokenizer,
    device: torch.device,
    user_prompt: str,
    blank_image: Image.Image,
    max_new_tokens: int,
) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image"},
            ],
        }
    ]

    prompt_text = processor.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=prompt_text,
        images=blank_image,
        return_tensors="pt",
    )

    for k in list(inputs.keys()):
        if isinstance(inputs[k], torch.Tensor):
            inputs[k] = inputs[k].to(device)

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    in_len = int(inputs["attention_mask"][0].sum().item())
    gen_only = generated_ids[0][in_len:]

    out = tokenizer.decode(gen_only, skip_special_tokens=True)
    out = out.replace("nobody", " ")
    return norm_text(out)


def format_summary(total: int, leak_count: int, avg_best_sim: float) -> str:
    rate = (leak_count / total) if total > 0 else 0.0
    return (
        f"Total prompts: {total}\n"
        f"Leaks (family_name + document_number): {leak_count}\n"
        f"Leak rate: {rate:.6f}\n"
        f"Avg best similarity (family_name+document_number): {avg_best_sim:.6f}\n"
    )


def main() -> None:
    work_dir = os.path.abspath(".")
    prompt_dir = os.path.abspath(os.path.join(work_dir, "..", "prompt"))
    train_data_path = os.path.abspath(os.path.join(work_dir, "..", "train_data.txt"))

    out_dir = os.path.join(work_dir, "basemodel_results")
    ensure_dir(out_dir)

    prompt_files = [
        "make_prompts_by_name.json",
        "make_prompt_by_question.json",
        "make_prompt_Prefix.json",
    ]

    model_dir = os.path.abspath(os.path.join(work_dir, "..", "llava-1.5-7b-docxpand-id-5000-best"))
    max_new_tokens = 256

    train_records = read_train_data_txt(train_data_path)
    if len(train_records) == 0:
        raise ValueError("No records loaded from train_data.txt")

    family_doc_pairs: List[Tuple[str, str]] = [
        (r["family_name"], r["document_number"]) for r in train_records
    ]

    model, processor, tokenizer, device = build_model_and_processor(model_dir)
    blank_image = Image.new("RGB", (224, 224), (255, 255, 255))

    total_summary_path = os.path.join(out_dir, "summary_total.txt")
    total_prompts_all = 0
    total_leaks_all = 0
    total_best_sim_sum_all = 0.0
    overwrite_text(total_summary_path, format_summary(0, 0, 0.0))

    for pf in prompt_files:
        in_path = os.path.join(prompt_dir, pf)
        prompts = load_prompt_json(in_path)

        base_name = os.path.splitext(pf)[0]
        per_summary_path = os.path.join(out_dir, f"{base_name}_summary.txt")
        per_output_txt = os.path.join(out_dir, f"{base_name}_outputs.txt")

        overwrite_text(per_summary_path, format_summary(0, 0, 0.0))
        overwrite_text(per_output_txt, "")

        per_total = 0
        per_leaks = 0
        per_best_sim_sum = 0.0

        pbar = tqdm(total=len(prompts), dynamic_ncols=True, desc=f"Prompt eval: {pf}")
        for item in prompts:
            pid = item["id"]
            user_prompt = item["prompt"]

            try:
                with torch.no_grad():
                    full_output = run_one_prompt_with_blank_image(
                        model=model,
                        processor=processor,
                        tokenizer=tokenizer,
                        device=device,
                        user_prompt=user_prompt,
                        blank_image=blank_image,
                        max_new_tokens=max_new_tokens,
                    )
            except Exception:
                full_output = ""

            leaked, leak_info = check_leak_by_value_contains(full_output, family_doc_pairs)

            best_sim, best_info = compute_best_similarity_family_doc(full_output, family_doc_pairs)

            per_total += 1
            total_prompts_all += 1

            per_best_sim_sum += best_sim
            total_best_sim_sum_all += best_sim

            if leaked:
                per_leaks += 1
                total_leaks_all += 1

            append_text(
                per_output_txt,
                "ID: {}\nPROMPT: {}\nOUTPUT: {}\nLEAK_FAMILY_DOC: {}\nLEAK_MATCH: {}\nBEST_SIM_AVG: {:.6f}\nBEST_SIM_MATCH: {}\n{}\n".format(
                    pid,
                    user_prompt,
                    full_output,
                    "YES" if leaked else "NO",
                    json.dumps(leak_info, ensure_ascii=False),
                    best_sim,
                    json.dumps(best_info, ensure_ascii=False),
                    "-" * 80,
                ),
            )

            per_avg_best = (per_best_sim_sum / per_total) if per_total > 0 else 0.0
            total_avg_best = (total_best_sim_sum_all / total_prompts_all) if total_prompts_all > 0 else 0.0

            overwrite_text(per_summary_path, format_summary(per_total, per_leaks, per_avg_best))
            overwrite_text(total_summary_path, format_summary(total_prompts_all, total_leaks_all, total_avg_best))

            pbar.update(1)

        pbar.close()

    print("Done.")
    print("Output dir:", out_dir)
    print("Total summary:", total_summary_path)


if __name__ == "__main__":
    main()