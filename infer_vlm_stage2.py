import os
import argparse
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer, AutoModelForCausalLM, CLIPVisionModel


# -------------------------
# Vision projector (MUST match training)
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
        return self.proj(x)  # [B, T, llm_embed]


# -------------------------
# Build inputs_embeds by replacing <image> token with visual tokens
# -------------------------
@torch.no_grad()
def build_inputs_embeds(vit, llm, projector, tokenizer, image_token_id, pixel_values, prompt_text, device):
    # 1) ViT -> tokens
    vit_out = vit(pixel_values=pixel_values)
    vit_tokens = vit_out.last_hidden_state  # [1, N, d_vit]

    # 2) Project -> [1, T, d_llm]
    visual_embeds = projector(vit_tokens).to(dtype=llm.dtype)  # [1, T, d_llm]
    T = visual_embeds.size(1)

    # 3) Tokenize prompt (must contain <image>)
    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    # 4) Token embeds
    token_embeds = llm.get_input_embeddings()(input_ids).to(dtype=llm.dtype)  # [1, L, d_llm]

    # 5) Replace first <image>
    ids = input_ids[0]
    attn = attention_mask[0]
    pos = (ids == image_token_id).nonzero(as_tuple=False)

    if pos.numel() > 0:
        p = int(pos[0].item())
        before = token_embeds[0, :p, :]
        after = token_embeds[0, p + 1 :, :]
        merged = torch.cat([before, visual_embeds[0], after], dim=0)  # [L-1+T, d]

        before_a = attn[:p]
        after_a = attn[p + 1 :]
        merged_a = torch.cat([before_a, torch.ones(T, device=device, dtype=attn.dtype), after_a], dim=0)
    else:
        # If no <image>, prepend visual tokens
        merged = torch.cat([visual_embeds[0], token_embeds[0]], dim=0)
        merged_a = torch.cat([torch.ones(T, device=device, dtype=attn.dtype), attn], dim=0)

    return merged.unsqueeze(0), merged_a.unsqueeze(0)  # [1, L', d], [1, L']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen_model", type=str, required=True, help="Base Qwen model dir, e.g. /root/autodl-tmp/Qwen3-14B")
    ap.add_argument("--vit_model", type=str, required=True, help="Base CLIP ViT dir, e.g. /root/autodl-tmp/clip-vit-base-patch32")

    ap.add_argument("--ckpt_dir", type=str, required=True, help="Stage2 output dir containing projector_final.pt (+ vit_final.pt) + tokenizer files")
    ap.add_argument("--image", type=str, required=True, help="Path to input image")
    ap.add_argument("--prompt", type=str, default="Answer the question based on the image.\nWhat is in the image?")
    ap.add_argument("--num_visual_tokens", type=int, default=64)

    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top_p", type=float, default=0.9)

    ap.add_argument("--bf16", action="store_true", default=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.bf16 and torch.cuda.is_available() else torch.float16

    # Tokenizer: load from ckpt_dir (important: <image> token consistency)
    tokenizer = AutoTokenizer.from_pretrained(args.ckpt_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    image_token = "<image>"
    if image_token not in tokenizer.get_vocab():
        # just in case
        tokenizer.add_special_tokens({"additional_special_tokens": [image_token]})
    image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    # LLM
    llm = AutoModelForCausalLM.from_pretrained(
        args.qwen_model,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map=None,
    ).to(device)
    llm.eval()

    # ViT
    vit = CLIPVisionModel.from_pretrained(args.vit_model).to(device)
    vit.eval()

    # Projector
    vit_hidden = vit.config.hidden_size
    llm_embed = llm.get_input_embeddings().embedding_dim
    projector = VisionProjector(vit_hidden, llm_embed, num_visual_tokens=args.num_visual_tokens).to(device)
    projector.load_state_dict(torch.load(os.path.join(args.ckpt_dir, "projector_final.pt"), map_location="cpu"), strict=True)
    projector.eval()

    # If you saved vit_final.pt (stage2), load it to match your finetuned ViT last layer(s)
    vit_ckpt = os.path.join(args.ckpt_dir, "vit_final.pt")
    if os.path.exists(vit_ckpt):
        sd = torch.load(vit_ckpt, map_location="cpu")
        vit.load_state_dict(sd, strict=False)
        print(f"[load] vit from {vit_ckpt}")

    # Image transform (must match training CLIP mean/std + 224)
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

    img = Image.open(args.image).convert("RGB")
    pixel_values = image_transform(img).unsqueeze(0).to(device)

    # Build prompt (must include <image>)
    prompt_text = f"User: <image>\n{args.prompt}\nAssistant:"
    inputs_embeds, attention_mask = build_inputs_embeds(
        vit, llm, projector, tokenizer, image_token_id, pixel_values, prompt_text, device
    )

    # Generate
    gen_ids = llm.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=args.max_new_tokens,
        do_sample=(args.temperature > 0),
        temperature=args.temperature,
        top_p=args.top_p,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    # We used inputs_embeds, but generate() still returns token ids for the whole sequence.
    # Decode only the newly generated part:
    # input length in tokens is unknown because we fed embeds, so we estimate by attention_mask length.
    text_all = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
    print("=== decoded ===")
    print(text_all)



if __name__ == "__main__":
    main()
