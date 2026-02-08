# train_vit_qwen3_align_sft.py
# ViT encoder + projector + Qwen3-4B (text) alignment training (SFT)
# Data format (JSONL each line):
# {"image":"train2017/000000175011.jpg","prompt":"Describe this image.","response":"..."}

# Run example:
# python train_stage1_vit_qwen3_align_sft.py \
#   --train_jsonl /root/autodl-tmp/dataset_sft/coco_captions_train2017.jsonl \
#   --image_root /root/autodl-tmp/COCO2017 \
#   --qwen_model /root/autodl-tmp/Qwen3-14B \
#   --vit_model /root/autodl-tmp/clip-vit-base-patch32  \
#   --output_dir /root/autodl-tmp/ckpt_coco_align \
#   --batch_size 16 \
#   --grad_accum 2 \
#   --num_visual_tokens 64 \
#   --max_steps 20000 \
#   --num_workers 4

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
# Dataset
# -------------------------

class JsonlImageTextDataset(Dataset):
    def __init__(self, jsonl_path: str, image_root: str):
        self.image_root = image_root
        self.items = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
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
        }


# -------------------------
# Vision projector
# -------------------------

class VisionProjector(nn.Module):
    """
    ViT tokens -> fixed number of visual tokens -> map to LLM embed dim.
    Uses a light Perceiver-like resampler (learned queries + cross-attn).
    """
    def __init__(self, vit_hidden: int, llm_embed: int, num_visual_tokens: int = 32):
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
        # vit_tokens: [B, N, vit_hidden]
        B, N, D = vit_tokens.shape
        q = self.query.unsqueeze(0).expand(B, -1, -1)  # [B, T, D]
        x, _ = self.attn(q, vit_tokens, vit_tokens, need_weights=False)
        x = self.ln(x)
        return self.proj(x)  # [B, T, llm_embed]


# -------------------------
# Multimodal wrapper
# -------------------------

class ViTQwenAlignModel(nn.Module):
    def __init__(
        self,
        vit: CLIPVisionModel,
        llm: AutoModelForCausalLM,
        projector: VisionProjector,
        image_token_id: int,
    ):
        super().__init__()
        self.vit = vit
        self.llm = llm
        self.projector = projector
        self.image_token_id = image_token_id

    def forward(
        self,
        pixel_values: torch.Tensor,          # [B, 3, H, W]
        input_ids: torch.Tensor,             # [B, L]
        attention_mask: torch.Tensor,        # [B, L]
        labels: Optional[torch.Tensor] = None,
    ):
        # 1) ViT encode
        vit_out = self.vit(pixel_values=pixel_values)
        vit_tokens = vit_out.last_hidden_state  # [B, N, vit_hidden]

        # 2) Project visual tokens to LLM embedding space
        visual_embeds = self.projector(vit_tokens).to(dtype=self.llm.dtype)  # ✅ cast to llm dtype
        T = visual_embeds.shape[1]
        device = input_ids.device

        # 3) Get token embeddings from LLM
        token_embeds = self.llm.get_input_embeddings()(input_ids).to(dtype=self.llm.dtype)  # ✅ cast to llm dtype
        
        # 4) Replace the first <image> token with T visual tokens
        new_embeds_list, new_attn_list, new_labels_list = [], [], []
        B, L = input_ids.shape

        for b in range(B):
            ids = input_ids[b]
            attn = attention_mask[b]
            lbl = labels[b] if labels is not None else None

            pos = (ids == self.image_token_id).nonzero(as_tuple=False)
            if pos.numel() > 0:
                p = int(pos[0].item())
                before = token_embeds[b, :p, :]
                after = token_embeds[b, p+1:, :]
                merged = torch.cat([before, visual_embeds[b], after], dim=0)

                before_a = attn[:p]
                after_a = attn[p+1:]
                merged_a = torch.cat([before_a, torch.ones(T, device=device, dtype=attn.dtype), after_a], dim=0)

                if lbl is not None:
                    before_l = lbl[:p]
                    after_l = lbl[p+1:]
                    merged_l = torch.cat(
                        [before_l, torch.full((T,), -100, device=device, dtype=lbl.dtype), after_l],
                        dim=0
                    )
                else:
                    merged_l = None
            else:
                # If prompt has no <image>, prepend visual tokens
                merged = torch.cat([visual_embeds[b], token_embeds[b]], dim=0)
                merged_a = torch.cat([torch.ones(T, device=device, dtype=attn.dtype), attn], dim=0)
                if lbl is not None:
                    merged_l = torch.cat([torch.full((T,), -100, device=device, dtype=lbl.dtype), lbl], dim=0)
                else:
                    merged_l = None

            new_embeds_list.append(merged)
            new_attn_list.append(merged_a)
            if labels is not None:
                new_labels_list.append(merged_l)

        # 5) Pad to max length
        max_len = max(x.shape[0] for x in new_embeds_list)
        D = new_embeds_list[0].shape[1]

        padded_embeds = torch.zeros((B, max_len, D), device=device, dtype=new_embeds_list[0].dtype)
        padded_attn = torch.zeros((B, max_len), device=device, dtype=attention_mask.dtype)
        padded_labels = None
        if labels is not None:
            padded_labels = torch.full((B, max_len), -100, device=device, dtype=labels.dtype)

        for b in range(B):
            n = new_embeds_list[b].shape[0]
            padded_embeds[b, :n, :] = new_embeds_list[b]
            padded_attn[b, :n] = new_attn_list[b]
            if labels is not None:
                padded_labels[b, :n] = new_labels_list[b]

        # 6) LLM forward
        out = self.llm(
            inputs_embeds=padded_embeds,
            attention_mask=padded_attn,
            labels=padded_labels,
        )
        return out


# -------------------------
# Collator
# -------------------------

@dataclass
class DataCollatorVLM:
    tokenizer: AutoTokenizer
    image_transform: Any
    max_length: int = 2048
    image_token: str = "<image>"

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        pixel_values = torch.stack([self.image_transform(x["image"]) for x in batch], dim=0)

        # Build text with <image> placeholder
        texts = []
        for x in batch:
            # Simple robust format (no strict chat template dependency)
            texts.append(
                f"User: {self.image_token}\n{x['prompt']}\nAssistant: {x['response']}{self.tokenizer.eos_token}"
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

        # Mask prompt tokens; only learn to generate the response
        labels = input_ids.clone()
        assistant_ids = self.tokenizer("Assistant:", add_special_tokens=False)["input_ids"]

        for i in range(input_ids.size(0)):
            ids = input_ids[i].tolist()
            start = None
            for j in range(0, len(ids) - len(assistant_ids) + 1):
                if ids[j:j+len(assistant_ids)] == assistant_ids:
                    start = j + len(assistant_ids)
            if start is None:
                labels[i, :] = -100
            else:
                labels[i, :start] = -100

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# -------------------------
# Train
# -------------------------

def set_seed(seed: int):
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--image_root", type=str, required=True)
    parser.add_argument("--qwen_model", type=str, required=True)
    parser.add_argument("--vit_model", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--num_visual_tokens", type=int, default=32)

    parser.add_argument("--freeze_llm", action="store_true", default=True)
    parser.add_argument("--unfreeze_llm", action="store_true", default=False)
    parser.add_argument("--freeze_vit", action="store_true", default=True)
    parser.add_argument("--unfreeze_vit", action="store_true", default=False)
    
    parser.add_argument("--resume_projector", type=str, default="")
    parser.add_argument("--resume_step", type=int, default=0)


    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=500)
    args = parser.parse_args()

    if args.unfreeze_llm:
        args.freeze_llm = False
    if args.unfreeze_vit:
        args.freeze_vit = False

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Add special <image> token
    image_token = "<image>"
    if image_token not in tokenizer.get_vocab():
        tokenizer.add_tokens([image_token], special_tokens=True)
    image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    # LLM
    dtype = torch.bfloat16 if args.bf16 and torch.cuda.is_available() else torch.float16
    llm = AutoModelForCausalLM.from_pretrained(
        args.qwen_model,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=None,
    )
    llm.resize_token_embeddings(len(tokenizer))

    # ViT
    vit = CLIPVisionModel.from_pretrained(args.vit_model)

    # Freeze by default (train projector only)
    if args.freeze_llm:
        for p in llm.parameters():
            p.requires_grad = False
    if args.freeze_vit:
        for p in vit.parameters():
            p.requires_grad = False

    vit_hidden = vit.config.hidden_size
    llm_embed_dim = llm.get_input_embeddings().embedding_dim
    projector = VisionProjector(vit_hidden, llm_embed_dim, num_visual_tokens=args.num_visual_tokens)
    if args.resume_projector:
        sd = torch.load(args.resume_projector, map_location="cpu")
        projector.load_state_dict(sd, strict=True)
        print(f"[resume] loaded projector from {args.resume_projector}")

    model = ViTQwenAlignModel(vit=vit, llm=llm, projector=projector, image_token_id=image_token_id)
    model.to(device)
    model.train()

    # Data
    def pil_to_tensor_no_numpy(img: Image.Image) -> torch.Tensor:
        # img: PIL RGB
        img = img.convert("RGB")
        w, h = img.size
        # torch.frombuffer 不走 numpy
        t = torch.frombuffer(img.tobytes(), dtype=torch.uint8)
        t = t.view(h, w, 3).permute(2, 0, 1).contiguous()  # [3,H,W]
        return t.float().div(255.0)
    
    image_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Lambda(pil_to_tensor_no_numpy),  # ✅ 替代 ToTensor
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),

    ])

    ds = JsonlImageTextDataset(args.train_jsonl, args.image_root)
    collator = DataCollatorVLM(tokenizer=tokenizer, image_transform=image_transform, max_length=args.max_length)

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
        drop_last=True,
    )

    # Optimizer
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if len(trainable_params) == 0:
        raise RuntimeError("No trainable parameters. Unfreeze something or ensure projector is trainable.")
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps,
    )

    optimizer.zero_grad(set_to_none=True)
    step = args.resume_step
    t0 = time.time()

    while step < args.max_steps:
        for batch in dl:
            if step >= args.max_steps:
                break

            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            out = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = out.loss / args.grad_accum
            loss.backward()

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % args.log_every == 0:
                lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                print(f"step={step} loss={(loss.item()*args.grad_accum):.4f} lr={lr:.2e} elapsed={elapsed/60:.1f}min")

            if args.save_every > 0 and step > 0 and step % args.save_every == 0:
                # Save only projector + tokenizer (LLM/ViT are frozen typically)
                save_path = os.path.join(args.output_dir, f"projector_step{step}.pt")
                torch.save(model.projector.state_dict(), save_path)
                tokenizer.save_pretrained(args.output_dir)
                print(f"[saved] {save_path}")

            step += 1

    torch.save(model.projector.state_dict(), os.path.join(args.output_dir, "projector_final.pt"))
    tokenizer.save_pretrained(args.output_dir)
    print("Training finished.")
    print("Saved projector to:", os.path.join(args.output_dir, "projector_final.pt"))


if __name__ == "__main__":
    main()
