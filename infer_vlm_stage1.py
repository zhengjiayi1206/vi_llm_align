# python infer_vit_qwen3.py \
#   --image /root/autodl-tmp/COCO2017/val2017/000000000139.jpg \
#   --ckpt_dir /root/autodl-tmp/ckpt_coco_align \
#   --qwen_model /root/autodl-tmp/Qwen3-4B \
#   --vit_model /root/autodl-tmp/vit-base-patch16-224-in21k

import os
import argparse
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from transformers import AutoTokenizer, AutoModelForCausalLM, CLIPVisionModel



class VisionProjector(nn.Module):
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
        B, N, D = vit_tokens.shape
        q = self.query.unsqueeze(0).expand(B, -1, -1)
        x, _ = self.attn(q, vit_tokens, vit_tokens, need_weights=False)
        x = self.ln(x)
        return self.proj(x)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--ckpt_dir", type=str, required=True, help="训练输出目录（含 projector_final.pt + tokenizer）")
    ap.add_argument("--qwen_model", type=str, required=True)
    ap.add_argument("--vit_model", type=str, required=True)
    ap.add_argument("--num_visual_tokens", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_p", type=float, default=0.9)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda") else torch.float32

    # tokenizer（用训练输出目录里的，确保有 <image> token）
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    image_token = "<image>"
    image_token_id = tokenizer.convert_tokens_to_ids(image_token)
    if image_token_id == tokenizer.unk_token_id:
        raise RuntimeError("Tokenizer里找不到 <image> token，请确认训练时保存了 tokenizer。")

    # load models
    llm = AutoModelForCausalLM.from_pretrained(args.qwen_model, torch_dtype=dtype, trust_remote_code=True).to(device)
    vit = CLIPVisionModel.from_pretrained(args.vit_model).to(device, dtype=dtype)
    vit.eval()
    llm.eval()

    # projector
    vit_hidden = vit.config.hidden_size
    llm_embed_dim = llm.get_input_embeddings().embedding_dim
    projector = VisionProjector(vit_hidden, llm_embed_dim, num_visual_tokens=args.num_visual_tokens).to(device)
    proj_path = os.path.join(args.ckpt_dir, "projector_step1000.pt")
    projector.load_state_dict(torch.load(proj_path, map_location="cpu"))
    projector = projector.to(dtype=dtype)
    projector.eval()

    # image preprocess
    def pil_to_tensor_no_numpy(img: Image.Image) -> torch.Tensor:
        img = img.convert("RGB")
        w, h = img.size
        t = torch.frombuffer(img.tobytes(), dtype=torch.uint8)
        t = t.view(h, w, 3).permute(2, 0, 1).contiguous()  # [3,H,W]
        return t.float().div(255.0)
    
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Lambda(pil_to_tensor_no_numpy),  # ✅ 替代 ToTensor()
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        )
    ])
    
    img = Image.open(args.image).convert("RGB")
    pixel_values = tfm(img).unsqueeze(0).to(device, dtype=dtype)

    # vision -> visual embeds
    vit_out = vit(pixel_values=pixel_values)
    vit_tokens = vit_out.last_hidden_state.to(dtype=dtype)  # [1, N, Dv]
    visual_embeds = projector(vit_tokens).to(dtype=llm.dtype)  # [1, T, Dl]
    T = visual_embeds.shape[1]

    # build prompt
    prompt = f"User: {image_token}\nIs there any text in the image?\nAssistant:"
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)

    # token embeds
    token_embeds = llm.get_input_embeddings()(input_ids).to(dtype=llm.dtype)

    # replace first <image> token with visual tokens
    ids = input_ids[0]
    pos = (ids == image_token_id).nonzero(as_tuple=False)
    if pos.numel() == 0:
        # no <image> found, prepend
        merged = torch.cat([visual_embeds[0], token_embeds[0]], dim=0)
        merged_attn = torch.cat([torch.ones(T, device=device, dtype=attn.dtype), attn[0]], dim=0)
    else:
        p = int(pos[0].item())
        before = token_embeds[0, :p, :]
        after = token_embeds[0, p+1:, :]
        merged = torch.cat([before, visual_embeds[0], after], dim=0)
        before_a = attn[0, :p]
        after_a = attn[0, p+1:]
        merged_attn = torch.cat([before_a, torch.ones(T, device=device, dtype=attn.dtype), after_a], dim=0)

    inputs_embeds = merged.unsqueeze(0)              # [1, L', D]
    attention_mask = merged_attn.unsqueeze(0)        # [1, L']

    # generate
    out_ids = llm.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=args.max_new_tokens,
        do_sample=(args.temperature > 0),
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

    # 只解码新生成部分
    gen = out_ids[0].tolist()
    # 注意：generate 返回的是“完整序列”，但我们用的是 inputs_embeds，没有原 input_ids 可对齐长度
    # 这里简单全量 decode，然后把 prompt 去掉（如果能匹配上）
    text = tokenizer.decode(gen, skip_special_tokens=True)
    print("\n=== Model Output ===\n")
    print(text)


if __name__ == "__main__":
    main()
