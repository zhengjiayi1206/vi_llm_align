'''
python train_stage3_mixed_lora.py \
    --train_jsonl /root/autodl-tmp/dataset_sft/mixed_300k_4_3_3.jsonl \
    --image_root /root/autodl-tmp/COCO2017 \
    --qwen_model /root/autodl-tmp/Qwen3-14B \
    --vit_model /root/autodl-tmp/clip-vit-base-patch32   --resume_projector /root/autodl-tmp/ckpt_stage2_mixed_resume34000/projector_final.pt   --resume_vit /root/autodl-tmp/ckpt_stage2_mixed_resume34000/vit_final.pt \
    --output_dir /root/autodl-tmp/ckpt_stage3   --batch_size 4   --grad_accum 4   --max_steps 48000   --lr_lora 1e-4
'''

import os
import json
import time
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from PIL import Image
from torchvision import transforms

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    CLIPVisionModel,
    get_cosine_schedule_with_warmup,
)


# -------------------------
# Dataset (mixed jsonl)
# -------------------------

class MixedJsonlDataset(Dataset):
    """
    Each line:
    {"image": "...", "prompt": "...", "response": "...", "task": "vqa"|"caption"}
    """
    def __init__(self, jsonl_path: str, image_root: str):
        self.image_root = image_root
        self.items = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                # allow missing task -> treat as caption
                if "task" not in obj:
                    obj["task"] = "caption"
                assert "image" in obj and "prompt" in obj and "response" in obj
                self.items.append(obj)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        obj = self.items[idx]
        img_path = os.path.join(self.image_root, obj["image"])
        image = Image.open(img_path).convert("RGB")
        return {
            "image": image,
            "prompt": obj["prompt"],
            "response": obj["response"],
            "task": obj.get("task", "caption"),
        }


# -------------------------
# Vision projector
# -------------------------

class VisionProjector(nn.Module):
    """Perceiver-style resampler: ViT tokens -> fixed T visual tokens -> LLM embedding space"""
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
        return self.proj(x)  # [B, T, llm_embed]


# -------------------------
# Multimodal wrapper
# -------------------------

class ViTQwenAlignModel(nn.Module):
    def __init__(self, vit: CLIPVisionModel, llm: AutoModelForCausalLM, projector: VisionProjector, image_token_id: int):
        super().__init__()
        self.vit = vit
        self.llm = llm
        self.projector = projector
        self.image_token_id = image_token_id

    def forward(self, pixel_values, input_ids, attention_mask, labels=None):
        vit_out = self.vit(pixel_values=pixel_values)
        vit_tokens = vit_out.last_hidden_state

        visual_embeds = self.projector(vit_tokens).to(dtype=self.llm.dtype)
        T = visual_embeds.size(1)
        device = input_ids.device

        token_embeds = self.llm.get_input_embeddings()(input_ids).to(dtype=self.llm.dtype)

        B, _ = input_ids.shape
        new_embeds, new_attn, new_labels = [], [], []

        for b in range(B):
            ids = input_ids[b]
            attn = attention_mask[b]
            lbl = labels[b] if labels is not None else None

            pos = (ids == self.image_token_id).nonzero(as_tuple=False)
            if pos.numel() > 0:
                p = int(pos[0].item())
                merged = torch.cat([token_embeds[b, :p], visual_embeds[b], token_embeds[b, p+1:]], dim=0)
                merged_a = torch.cat([attn[:p], torch.ones(T, device=device, dtype=attn.dtype), attn[p+1:]], dim=0)
                if lbl is not None:
                    merged_l = torch.cat(
                        [lbl[:p], torch.full((T,), -100, device=device, dtype=lbl.dtype), lbl[p+1:]],
                        dim=0,
                    )
                else:
                    merged_l = None
            else:
                merged = torch.cat([visual_embeds[b], token_embeds[b]], dim=0)
                merged_a = torch.cat([torch.ones(T, device=device, dtype=attn.dtype), attn], dim=0)
                merged_l = (
                    torch.cat([torch.full((T,), -100, device=device, dtype=lbl.dtype), lbl], dim=0)
                    if lbl is not None else None
                )

            new_embeds.append(merged)
            new_attn.append(merged_a)
            if labels is not None:
                new_labels.append(merged_l)

        max_len = max(x.size(0) for x in new_embeds)
        D = new_embeds[0].size(1)

        padded_embeds = torch.zeros((B, max_len, D), device=device, dtype=new_embeds[0].dtype)
        padded_attn = torch.zeros((B, max_len), device=device, dtype=attention_mask.dtype)
        padded_labels = (
            torch.full((B, max_len), -100, device=device, dtype=labels.dtype)
            if labels is not None else None
        )

        for b in range(B):
            n = new_embeds[b].size(0)
            padded_embeds[b, :n] = new_embeds[b]
            padded_attn[b, :n] = new_attn[b]
            if labels is not None:
                padded_labels[b, :n] = new_labels[b]

        return self.llm(inputs_embeds=padded_embeds, attention_mask=padded_attn, labels=padded_labels)


# -------------------------
# Collator (task-aware)
# -------------------------

@dataclass
class DataCollatorStage2:
    tokenizer: AutoTokenizer
    image_transform: Any
    max_length: int = 1024
    image_token: str = "<image>"
    vqa_prefix: str = "Answer the question based on the image."
    add_task_field: bool = True

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        pixel_values = torch.stack([self.image_transform(x["image"]) for x in batch], dim=0)

        texts = []
        tasks = []
        responses = []

        for x in batch:
            task = x.get("task", "caption")
            tasks.append(task)
            responses.append(str(x["response"]))

            if task == "vqa":
                prompt = f"{self.vqa_prefix}\n{x['prompt']}"
            else:
                prompt = x["prompt"]

            texts.append(
                f"User: {self.image_token}\n{prompt}\nAssistant: {x['response']}{self.tokenizer.eos_token}"
            )

        enc = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )

        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        # labels: only compute loss on assistant answer tokens
        labels = input_ids.clone()
        assistant_ids = self.tokenizer("Assistant:", add_special_tokens=False)["input_ids"]

        for i in range(input_ids.size(0)):
            ids = input_ids[i].tolist()
            start = None
            for j in range(len(ids) - len(assistant_ids) + 1):
                if ids[j:j + len(assistant_ids)] == assistant_ids:
                    start = j + len(assistant_ids)
            if start is None:
                labels[i].fill_(-100)
            else:
                labels[i, :start] = -100

        out = {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        # for yes/no down-weight
        if self.add_task_field:
            out["tasks"] = tasks
            out["responses"] = responses
        return out


# -------------------------
# Utils
# -------------------------

def set_seed(seed: int):
    import random as pyrand
    pyrand.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def unfreeze_vit_last_layers(vit: CLIPVisionModel, num_layers: int):
    # freeze all first
    for p in vit.parameters():
        p.requires_grad = False
    if num_layers <= 0:
        print("[vit] kept fully frozen")
        return
    layers = vit.vision_model.encoder.layers
    total = len(layers)
    for i in range(max(0, total - num_layers), total):
        for p in layers[i].parameters():
            p.requires_grad = True
    print(f"[vit] unfroze last {num_layers}/{total} layers")


def state_to_cpu(sd: dict) -> dict:
    return {k: v.detach().cpu() for k, v in sd.items()}


def is_yesno(s: str) -> bool:
    t = s.strip().lower()
    return t == "yes" or t == "no"


# -------------------------
# Train
# -------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--image_root", type=str, required=True)

    parser.add_argument("--qwen_model", type=str, required=True)
    parser.add_argument("--vit_model", type=str, required=True)

    parser.add_argument("--resume_projector", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=4)

    parser.add_argument("--num_visual_tokens", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=387)

    parser.add_argument("--resume_vit", type=str, default="")
    parser.add_argument("--start_step", type=int, default=0)


    parser.add_argument("--max_steps", type=int, default=8000)
    parser.add_argument("--warmup_steps", type=int, default=200)

    parser.add_argument("--lr_projector", type=float, default=5e-5)
    parser.add_argument("--lr_vit", type=float, default=5e-6)  # 1/10
    parser.add_argument("--weight_decay_vit", type=float, default=0.05)

    parser.add_argument("--unfreeze_vit_layers", type=int, default=1)

    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=3)

    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=1000)

    parser.add_argument("--lr_lora", type=float, default=1e-5)

    # yes/no down-weight
    parser.add_argument("--yesno_weight", type=float, default=0.2)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    image_token = "<image>"
    if image_token not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({"additional_special_tokens": [image_token]})
    image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    # LLM (frozen)
    dtype = torch.bfloat16 if args.bf16 and torch.cuda.is_available() else torch.float16

    from peft import LoraConfig, get_peft_model

    dtype = torch.bfloat16 if args.bf16 and torch.cuda.is_available() else torch.float16
    llm = AutoModelForCausalLM.from_pretrained(
        args.qwen_model,
        torch_dtype=dtype,
        trust_remote_code=True,
    )

    # 先 resize（因为你加了 <image> special token）
    llm.resize_token_embeddings(len(tokenizer))

    # ✅ 挂 LoRA（这一步你之前缺了）
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],  # 如想更强可加 "k_proj","o_proj"
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    llm = get_peft_model(llm, lora_config)

    # ✅ 不要再全冻结 llm 了（LoRA 会自动只让 lora_* 可训练）
    # for p in llm.parameters():
    #     p.requires_grad = False

    llm.print_trainable_parameters()


    # ViT + unfreeze last k layers
    vit = CLIPVisionModel.from_pretrained(args.vit_model)
    # 先加载 vit ckpt（如果有）
    if args.resume_vit:
        vit.load_state_dict(torch.load(args.resume_vit, map_location="cpu"), strict=False)
        print(f"[resume] loaded vit from {args.resume_vit}")

    unfreeze_vit_last_layers(vit, args.unfreeze_vit_layers)

    # Projector
    projector = VisionProjector(
        vit_hidden=vit.config.hidden_size,
        llm_embed=llm.get_input_embeddings().embedding_dim,
        num_visual_tokens=args.num_visual_tokens,
    )
    projector.load_state_dict(torch.load(args.resume_projector, map_location="cpu"), strict=True)
    print(f"[resume] loaded projector from {args.resume_projector}")

    model = ViTQwenAlignModel(vit=vit, llm=llm, projector=projector, image_token_id=image_token_id).to(device)
    model.train()

    # Image transform (CLIP mean/std)
    def pil_to_tensor_no_numpy(img: Image.Image) -> torch.Tensor:
        img = img.convert("RGB")
        w, h = img.size
        t = torch.frombuffer(img.tobytes(), dtype=torch.uint8)
        t = t.view(h, w, 3).permute(2, 0, 1).contiguous()
        return t.float().div(255.0)

    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Lambda(pil_to_tensor_no_numpy),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),
    ])

    # Data
    ds = MixedJsonlDataset(args.train_jsonl, args.image_root)
    collator = DataCollatorStage2(tokenizer=tokenizer, image_transform=image_transform, max_length=args.max_length)

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
        drop_last=True,
    )

    # Optimizer param groups (projector lr, vit lr)
    # -------------------------
    # Optimizer param groups (确保互斥)
    # -------------------------
    vit_params = [p for p in model.vit.parameters() if p.requires_grad]
    proj_params = [p for p in model.projector.parameters() if p.requires_grad]

    # ✅ LoRA 参数：只从 llm 里取，并且只要带 lora 的（避免把别的 trainable 捞进来）
    lora_params = []
    for n, p in model.llm.named_parameters():
        if p.requires_grad and ("lora" in n.lower()):
            lora_params.append(p)

    # ---- 去重保护：确保三组互不重叠 ----
    vit_ids = set(map(id, vit_params))
    proj_ids = set(map(id, proj_params))

    # 把可能混进来的重复项剔除
    lora_params = [p for p in lora_params if (id(p) not in vit_ids and id(p) not in proj_ids)]

    # 额外断言：一旦重叠立刻报更清晰的错
    all_ids = []
    for group_name, plist in [("proj", proj_params), ("vit", vit_params), ("lora", lora_params)]:
        for p in plist:
            all_ids.append((group_name, id(p)))
    cnt = {}
    dups = []
    for g, pid in all_ids:
        cnt[pid] = cnt.get(pid, 0) + 1
    for g, pid in all_ids:
        if cnt[pid] > 1:
            dups.append((g, pid))
    if dups:
        raise RuntimeError(f"Duplicate params across groups! examples={dups[:5]}")

    param_groups = [
        {"params": proj_params, "lr": args.lr_projector, "weight_decay": 0.0},
    ]

    if len(vit_params) > 0:
        param_groups.append({"params": vit_params, "lr": args.lr_vit, "weight_decay": args.weight_decay_vit})

    if len(lora_params) == 0:
        raise RuntimeError("LoRA params is empty! 说明 LoRA 没挂上或 requires_grad 没打开。")
    param_groups.append({"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups)

    from transformers import get_cosine_schedule_with_warmup

    # 你现在的 step 是“micro-step”，但 scheduler.step() 只在 optimizer.step() 时调用
    # 所以训练步数应该按 “optimizer step” 计算
    num_optim_steps = args.max_steps // args.grad_accum
    warmup_steps = min(args.warmup_steps, max(1, num_optim_steps // 10))  # 可选：防止 warmup 太大

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_optim_steps,
    )

    print(f"[sched] optim_steps={num_optim_steps}, warmup={warmup_steps}")


    step = args.start_step
    t0 = time.time()
    # 在 scheduler 创建完之后加：
    if args.start_step > 0:
        for _ in range(args.start_step):
            scheduler.step()
        print(f"[resume] fast-forward scheduler to step {args.start_step}")

    while step < args.max_steps:
        for batch in dl:
            if step >= args.max_steps:
                break

            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            out = model(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out.loss  # scalar over batch

            # yes/no down-weight (only for vqa samples)
            tasks = batch.get("tasks", None)
            responses = batch.get("responses", None)
            if tasks is not None and responses is not None:
                # If ANY sample in batch is yes/no vqa, down-weight the batch a bit.
                # Simple + stable (won't require per-sample loss).
                yn = 0
                for t, r in zip(tasks, responses):
                    if t == "vqa" and is_yesno(r):
                        yn += 1
                if yn > 0:
                    frac = yn / len(tasks)
                    # blend weight: if half are yes/no, weight gets closer to yesno_weight
                    w = (1.0 - frac) * 1.0 + frac * args.yesno_weight
                    loss = loss * w

            loss = loss / args.grad_accum
            loss.backward()

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(proj_params + vit_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % args.log_every == 0:
                lr0 = optimizer.param_groups[0]["lr"]
                lrv = optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else 0.0
                print(
                    f"step={step} loss={loss.item()*args.grad_accum:.4f} "
                    f"lr_proj={lr0:.2e} lr_vit={lrv:.2e} "
                    f"time={(time.time()-t0)/60:.1f}m"
                )

            if args.save_every > 0 and step > 0 and step % args.save_every == 0:
                torch.save(state_to_cpu(model.projector.state_dict()),
                           os.path.join(args.output_dir, f"projector_step{step}.pt"))
                if len(vit_params) > 0:
                    torch.save(state_to_cpu(model.vit.state_dict()),
                               os.path.join(args.output_dir, f"vit_step{step}.pt"))
                tokenizer.save_pretrained(args.output_dir)
                model.llm.save_pretrained(os.path.join(args.output_dir, f"lora_step{step}"))

                print(f"[saved] step={step}")

            step += 1

    # final save
    torch.save(state_to_cpu(model.projector.state_dict()), os.path.join(args.output_dir, "projector_final.pt"))
    if len(vit_params) > 0:
        torch.save(state_to_cpu(model.vit.state_dict()), os.path.join(args.output_dir, "vit_final.pt"))
    tokenizer.save_pretrained(args.output_dir)
    model.llm.save_pretrained(os.path.join(args.output_dir, "lora"))

    print("Training finished.")


if __name__ == "__main__":
    main()
