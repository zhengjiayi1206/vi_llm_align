'''
python infer_vqa_with_lora.py \
  --parquet_dir /root/autodl-tmp/VQAv2/data \
  --split validation \
  --qwen_model /root/autodl-tmp/Qwen3-14B \
  --vit_model /root/autodl-tmp/clip-vit-base-patch32 \
  --vit_ckpt /root/autodl-tmp/ckpt_stage3/vit_step38000.pt \
  --projector_ckpt /root/autodl-tmp/ckpt_stage3/projector_step38000.pt \
  --lora_dir /root/autodl-tmp/ckpt_stage3/lora_step38000 \
  --out_dir /root/autodl-tmp/vqa_eval_step38000 \
  --max_samples 2000 \
  --max_new_tokens 16 \
  --temperature 0.2 \
  --top_p 0.9

`torch_dtype` is deprecated! Use `dtype` instead!
Loading checkpoint shards: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 8/8 [00:00<00:00, 409.60it/s]
[load] lora dir: /root/autodl-tmp/ckpt_stage3/lora_step38000
[load] vit ckpt: /root/autodl-tmp/ckpt_stage3/vit_step38000.pt
[data] validation files: 68
/root/autodl-tmp/infer_vqa_with_lora.py:103: UserWarning: The given buffer is not writable, and PyTorch does not support non-writable tensors. This means you can write to the underlying (supposedly non-writable) buffer using the tensor. You may want to copy the buffer to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at /pytorch/torch/csrc/utils/tensor_new.cpp:1578.)
  t = torch.frombuffer(img.tobytes(), dtype=torch.uint8)
The following generation flags are not valid and may be ignored: ['temperature', 'top_p', 'top_k']. Set `TRANSFORMERS_VERBOSITY=info` for more details.
[infer] 100 done | last=train | running soft=0.6133
[infer] 200 done | last=Yes | running soft=0.6467
[infer] 300 done | last=purple | running soft=0.6333
[infer] 400 done | last=No | running soft=0.6400
[infer] 500 done | last=No | running soft=0.6440
[infer] 600 done | last=red | running soft=0.6394
[infer] 700 done | last=5 | running soft=0.6376
[infer] 800 done | last=2 | running soft=0.6442
[infer] 900 done | last=yes | running soft=0.6456
[infer] 1000 done | last=Yes | running soft=0.6483
[infer] 1100 done | last=soccer ball | running soft=0.6442
[infer] 1200 done | last=riding | running soft=0.6461
[infer] 1300 done | last=Frisbee | running soft=0.6431
[infer] 1400 done | last=ketchup, mustard, on | running soft=0.6405
[infer] 1500 done | last=10 | running soft=0.6358
[infer] 1600 done | last=black | running soft=0.6325
[infer] 1700 done | last=red | running soft=0.6310
[infer] 1800 done | last=tennis | running soft=0.6298
[infer] 1900 done | last=zebra | running soft=0.6304
[infer] 2000 done | last=no | running soft=0.6298
[saved] submit: /root/autodl-tmp/vqa_eval_step38000/validation_preds_submit.json (num=2000)
[saved] details: /root/autodl-tmp/vqa_eval_step38000/validation_preds_with_gt.jsonl
[saved] metrics: /root/autodl-tmp/vqa_eval_step38000/validation_metrics.json
'''
from peft import PeftModel
import os
import glob
import json
import argparse
from typing import Dict, Any, List, Optional
import io
import re
import string
from collections import Counter

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

import pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM, CLIPVisionModel


# -------------------------
# Projector (MUST match your training)
# -------------------------
class VisionProjector(nn.Module):
    def __init__(self, vit_hidden: int, llm_embed: int, num_visual_tokens: int = 64):
        super().__init__()
        self.num_visual_tokens = num_visual_tokens
        self.query = nn.Parameter(torch.randn(num_visual_tokens, vit_hidden) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim=vit_hidden, num_heads=8, batch_first=True)
        self.ln = nn.LayerNorm(vit_hidden)
        self.proj = nn.Sequential(
            nn.Linear(vit_hidden, llm_embed),
            nn.GELU(),
            nn.Linear(llm_embed, llm_embed),
        )

    def forward(self, vit_tokens: torch.Tensor) -> torch.Tensor:
        B = vit_tokens.size(0)
        q = self.query.unsqueeze(0).expand(B, -1, -1)
        x, _ = self.attn(q, vit_tokens, vit_tokens, need_weights=False)
        x = self.ln(x)
        return self.proj(x)


class ViTQwenAlignModel(nn.Module):
    def __init__(self, vit: CLIPVisionModel, llm: AutoModelForCausalLM, projector: VisionProjector, image_token_id: int):
        super().__init__()
        self.vit = vit
        self.llm = llm
        self.projector = projector
        self.image_token_id = image_token_id

    @torch.no_grad()
    def build_mm_inputs(self, pixel_values, input_ids, attention_mask):
        vit_out = self.vit(pixel_values=pixel_values)
        vit_tokens = vit_out.last_hidden_state

        visual_embeds = self.projector(vit_tokens).to(dtype=self.llm.dtype)
        T = visual_embeds.size(1)
        device = input_ids.device

        token_embeds = self.llm.get_input_embeddings()(input_ids).to(dtype=self.llm.dtype)

        B, _ = input_ids.shape
        new_embeds, new_attn = [], []

        for b in range(B):
            ids = input_ids[b]
            attn = attention_mask[b]

            pos = (ids == self.image_token_id).nonzero(as_tuple=False)
            if pos.numel() > 0:
                p = int(pos[0].item())
                merged = torch.cat([token_embeds[b, :p], visual_embeds[b], token_embeds[b, p+1:]], dim=0)
                merged_a = torch.cat([attn[:p], torch.ones(T, device=device, dtype=attn.dtype), attn[p+1:]], dim=0)
            else:
                merged = torch.cat([visual_embeds[b], token_embeds[b]], dim=0)
                merged_a = torch.cat([torch.ones(T, device=device, dtype=attn.dtype), attn], dim=0)

            new_embeds.append(merged)
            new_attn.append(merged_a)

        max_len = max(x.size(0) for x in new_embeds)
        D = new_embeds[0].size(1)

        padded_embeds = torch.zeros((B, max_len, D), device=device, dtype=new_embeds[0].dtype)
        padded_attn = torch.zeros((B, max_len), device=device, dtype=attention_mask.dtype)

        for b in range(B):
            n = new_embeds[b].size(0)
            padded_embeds[b, :n] = new_embeds[b]
            padded_attn[b, :n] = new_attn[b]

        return padded_embeds, padded_attn


# -------------------------
# Image transform (MUST match training)
# -------------------------
def pil_to_tensor_no_numpy(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB")
    w, h = img.size
    t = torch.frombuffer(img.tobytes(), dtype=torch.uint8)
    t = t.view(h, w, 3).permute(2, 0, 1).contiguous()
    return t.float().div(255.0)


def build_image_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Lambda(pil_to_tensor_no_numpy),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),
    ])


# -------------------------
# VQA-style answer normalization + scoring
# -------------------------
_ARTICLES = {"a", "an", "the"}
_PUNCT = set(string.punctuation)

_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
    "couldnt": "couldn't", "couldntve": "couldn't've", "couldnt've": "couldn't've",
    "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't",
    "hasnt": "hasn't", "havent": "haven't", "hed": "he'd", "hed've": "he'd've",
    "hes": "he's", "howd": "how'd", "howll": "how'll", "hows": "how's",
    "Id've": "I'd've", "I'd": "I'd", "im": "i'm", "ive": "i've", "isnt": "isn't",
    "itd": "it'd", "itd've": "it'd've", "itll": "it'll", "lets": "let's",
    "mightnt": "mightn't", "mightnt've": "mightn't've", "mightve": "might've",
    "mustnt": "mustn't", "mustve": "must've", "neednt": "needn't",
    "notve": "not've", "oclock": "o'clock", "shant": "shan't",
    "shed": "she'd", "shed've": "she'd've", "shes": "she's",
    "shouldve": "should've", "shouldnt": "shouldn't", "shouldnt've": "shouldn't've",
    "somebodyd": "somebody'd", "somebodyd've": "somebody'd've",
    "somebodyll": "somebody'll", "somebodys": "somebody's",
    "someoned": "someone'd", "someoned've": "someone'd've",
    "someonell": "someone'll", "someones": "someone's",
    "somethingd": "something'd", "somethingd've": "something'd've",
    "somethingll": "something'll", "thats": "that's", "thered": "there'd",
    "thered've": "there'd've", "theres": "there's", "theyd": "they'd",
    "theyd've": "they'd've", "theyll": "they'll", "theyre": "they're",
    "theyve": "they've", "twas": "'twas", "wasnt": "wasn't",
    "wed": "we'd", "wed've": "we'd've", "weve": "we've", "werent": "weren't",
    "whatll": "what'll", "whatre": "what're", "whats": "what's",
    "whatve": "what've", "whens": "when's", "whered": "where'd",
    "wheres": "where's", "whereve": "where've", "whod": "who'd",
    "whod've": "who'd've", "wholl": "who'll", "whos": "who's",
    "whove": "who've", "wont": "won't", "wouldve": "would've",
    "wouldnt": "wouldn't", "yall": "y'all", "youd": "you'd",
    "youd've": "you'd've", "youll": "you'll", "youre": "you're",
    "youve": "you've",
}

def _process_punctuation(text: str) -> str:
    out = []
    for ch in text:
        if ch in _PUNCT:
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)

def _process_articles(text: str) -> str:
    words = text.split()
    words = [w for w in words if w not in _ARTICLES]
    return " ".join(words)

def vqa_normalize(ans: str) -> str:
    if ans is None:
        return ""
    ans = ans.strip().lower()
    ans = ans.split("\n")[0].strip()
    # 防止模型输出长解释：只取前 20 字符（你之前的逻辑保留）
    if len(ans) > 20:
        ans = ans[:20].strip()
    ans = _process_punctuation(ans)
    ans = re.sub(r"\s+", " ", ans).strip()
    ans = _process_articles(ans)
    ans = re.sub(r"\s+", " ", ans).strip()
    # contractions（可选：让 cant->can't 更贴近 GT）
    tokens = ans.split()
    tokens = [_CONTRACTIONS.get(t, t) for t in tokens]
    ans = " ".join(tokens).strip()
    return ans

def get_gt_answers(row) -> List[str]:
    # row["answers"] 是 ndarray(dtype=object)，里面元素是 dict
    if "answers" not in row or row["answers"] is None:
        return []
    arr = row["answers"]
    out = []
    try:
        for item in arr:
            if isinstance(item, dict) and "answer" in item:
                out.append(str(item["answer"]))
    except Exception:
        pass
    return out

def vqa_soft_score(pred: str, gt_list: List[str]) -> float:
    # VQAv2: score = min(1, count(pred in other humans)/3)
    # 等价实现：统计 gt 中 pred 出现次数 n -> min(1, n/3)
    if not gt_list:
        return 0.0
    pred_n = vqa_normalize(pred)
    gt_n = [vqa_normalize(x) for x in gt_list]
    n = sum(1 for x in gt_n if x == pred_n)
    return min(1.0, n / 3.0)

def majority_hit(pred: str, gt_list: List[str]) -> bool:
    if not gt_list:
        return False
    pred_n = vqa_normalize(pred)
    gt_n = [vqa_normalize(x) for x in gt_list]
    if not gt_n:
        return False
    most_common, _ = Counter(gt_n).most_common(1)[0]
    return pred_n == most_common


def row_get_image(row) -> Image.Image:
    img = row.get("image", None)
    if img is None:
        raise KeyError("No 'image' column found in parquet row.")

    if isinstance(img, dict):
        if "bytes" in img and img["bytes"] is not None:
            return Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        if "path" in img and img["path"] is not None:
            return Image.open(img["path"]).convert("RGB")

    if isinstance(img, (bytes, bytearray, memoryview)):
        b = img.tobytes() if isinstance(img, memoryview) else img
        return Image.open(io.BytesIO(b)).convert("RGB")

    if isinstance(img, Image.Image):
        return img.convert("RGB")

    raise TypeError(f"Unrecognized image field type: {type(img)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet_dir", type=str, required=True)
    parser.add_argument("--split", type=str, required=True, choices=["validation", "test", "testdev", "train"])

    parser.add_argument("--qwen_model", type=str, required=True)
    parser.add_argument("--vit_model", type=str, required=True)
    parser.add_argument("--projector_ckpt", type=str, required=True)
    parser.add_argument("--vit_ckpt", type=str, default="")

    # 输出目录（建议给一个目录，里面会生成多个文件）
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--num_visual_tokens", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=512)

    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--do_sample", action="store_true", default=False)

    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--max_samples", type=int, default=0, help="0 means no limit")
    parser.add_argument("--lora_dir", type=str, default="", help="path to lora_stepXXXX dir")


    args = parser.parse_args()
    max_samples = None if args.max_samples == 0 else args.max_samples

    os.makedirs(args.out_dir, exist_ok=True)
    out_submit = os.path.join(args.out_dir, f"{args.split}_preds_submit.json")
    out_jsonl = os.path.join(args.out_dir, f"{args.split}_preds_with_gt.jsonl")
    out_metrics = os.path.join(args.out_dir, f"{args.split}_metrics.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (args.bf16 and torch.cuda.is_available()) else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.qwen_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    image_token = "<image>"
    if image_token not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({"additional_special_tokens": [image_token]})
    image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    llm = AutoModelForCausalLM.from_pretrained(
        args.qwen_model,
        torch_dtype=dtype,
        trust_remote_code=True
    )
    llm.resize_token_embeddings(len(tokenizer))
    
    # ✅ 加载 LoRA adapter（关键）
    if args.lora_dir:
        llm = PeftModel.from_pretrained(llm, args.lora_dir)
        print(f"[load] lora dir: {args.lora_dir}")
    
    llm.eval().to(device)

    vit = CLIPVisionModel.from_pretrained(args.vit_model)
    if args.vit_ckpt:
        vit.load_state_dict(torch.load(args.vit_ckpt, map_location="cpu"), strict=False)
        print(f"[load] vit ckpt: {args.vit_ckpt}")
    vit.eval().to(device)

    projector = VisionProjector(
        vit_hidden=vit.config.hidden_size,
        llm_embed=llm.get_input_embeddings().embedding_dim,
        num_visual_tokens=args.num_visual_tokens,
    )
    projector.load_state_dict(torch.load(args.projector_ckpt, map_location="cpu"), strict=True)
    projector.eval().to(device)

    mm = ViTQwenAlignModel(vit=vit, llm=llm, projector=projector, image_token_id=image_token_id).eval().to(device)
    image_transform = build_image_transform()

    # 过滤 split 文件
    pattern = os.path.join(args.parquet_dir, f"{args.split}-*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files match: {pattern}")
    print(f"[data] {args.split} files: {len(files)}")

    submit_preds = []
    n = 0
    soft_sum = 0.0
    exact_sum = 0

    with open(out_jsonl, "w", encoding="utf-8") as fj:
        for fp in files:
            table = pq.read_table(fp)
            df = table.to_pandas()

            for _, row in df.iterrows():
                qid = int(row["question_id"]) if "question_id" in row else None
                question = row["question"] if "question" in row else row.get("questions", "")

                image = row_get_image(row)
                pixel_values = image_transform(image).unsqueeze(0).to(device)

                text = (
                    f"User: {image_token}\n"
                    f"You are a VQA system. Answer with ONE short answer (1-3 words). "
                    f"No explanation.\n"
                    f"Question: {question}\n"
                    f"Answer:"
                )

                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_length)
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)

                with torch.no_grad():
                    inputs_embeds, mm_attn = mm.build_mm_inputs(pixel_values, input_ids, attention_mask)
                    gen_ids = llm.generate(
                        inputs_embeds=inputs_embeds,
                        attention_mask=mm_attn,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=args.do_sample,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                out_text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
                # 兼容不同模板：直接找最后一个 "Answer:" 更稳
                cut = out_text.rfind("Answer:")
                if cut != -1:
                    ans = out_text[cut + len("Answer:"):].strip()
                else:
                    ans = out_text.strip()

                # 最后再做一次轻量截断，防长输出
                ans = ans.split("\n")[0].strip()
                if len(ans) > 20:
                    ans = ans[:20].strip()

                # 保存提交格式
                if qid is not None:
                    submit_preds.append({"question_id": qid, "answer": ans})
                else:
                    submit_preds.append({"answer": ans})

                # 评测（validation 才有 answers；test 可能没有）
                gt_answers = get_gt_answers(row) if "answers" in row else []
                soft = vqa_soft_score(ans, gt_answers) if gt_answers else None
                exact = majority_hit(ans, gt_answers) if gt_answers else None

                if soft is not None:
                    soft_sum += float(soft)
                if exact is not None:
                    exact_sum += int(bool(exact))

                # 写详细记录
                record = {
                    "question_id": qid,
                    "question": question,
                    "pred": ans,
                    "pred_norm": vqa_normalize(ans),
                    "gt_answers": gt_answers,
                    "gt_norm": [vqa_normalize(x) for x in gt_answers],
                    "soft_score": soft,
                    "majority_hit": exact,
                    "image_id": int(row["image_id"]) if "image_id" in row and row["image_id"] is not None else None,
                }
                fj.write(json.dumps(record, ensure_ascii=False) + "\n")

                n += 1
                if n % 100 == 0:
                    if soft is not None:
                        print(f"[infer] {n} done | last={ans} | running soft={soft_sum/max(1,n):.4f}")
                    else:
                        print(f"[infer] {n} done | last={ans}")

                if max_samples is not None and n >= max_samples:
                    break

            if max_samples is not None and n >= max_samples:
                break

    # 保存提交文件
    with open(out_submit, "w", encoding="utf-8") as f:
        json.dump(submit_preds, f, ensure_ascii=False)
    print(f"[saved] submit: {out_submit} (num={len(submit_preds)})")

    # 保存 metrics
    has_gt = (args.split == "validation" or args.split == "train")
    metrics = {"num_samples": n}
    if has_gt:
        metrics["vqa_soft_acc"] = soft_sum / max(1, n)
        metrics["majority_exact_acc"] = exact_sum / max(1, n)
    else:
        metrics["vqa_soft_acc"] = None
        metrics["majority_exact_acc"] = None

    with open(out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"[saved] details: {out_jsonl}")
    print(f"[saved] metrics: {out_metrics}")
    print(f"[done] metrics = {metrics}")


if __name__ == "__main__":
    main()
