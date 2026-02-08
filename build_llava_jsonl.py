import os
import json
import argparse
import random

def _clean_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return s.strip()

def _strip_image_token(s: str) -> str:
    # LLaVA human value often starts with "<image>\n..."
    s = s.replace("<image>\n", "").replace("<image>", "")
    return _clean_text(s)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llava_json", type=str, required=True,
                    help="Path to llava_instruct_150k.json")
    ap.add_argument("--image_root", type=str, required=True,
                    help="Where images are. e.g. /root/autodl-tmp/COCO2017/train2017")
    ap.add_argument("--out_jsonl", type=str, required=True,
                    help="Output jsonl for training")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_samples", type=int, default=0,
                    help="0 means use all")
    ap.add_argument("--mode", type=str, default="pairs",
                    choices=["pairs", "last_pair", "flatten"],
                    help="""
pairs: keep ALL human->gpt pairs as separate samples (recommended)
last_pair: only keep the LAST human->gpt pair per image
flatten: concatenate multi-turn history into one prompt, response=last answer (optional)
""")
    ap.add_argument("--add_prefix", action="store_true", default=True,
                    help="Add 'Answer the question based on the image.' before prompt")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    with open(args.llava_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    # optionally subsample
    if args.max_samples and args.max_samples > 0 and args.max_samples < len(data):
        data = rng.sample(data, args.max_samples)

    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)

    written = 0
    skipped_noimg = 0
    skipped_badpair = 0
    skipped_missing_file = 0

    with open(args.out_jsonl, "w", encoding="utf-8") as w:
        for ex in data:
            img = ex.get("image")
            convs = ex.get("conversations", [])
            if not img or not convs:
                skipped_noimg += 1
                continue

            img_path = os.path.join(args.image_root, img)
            if not os.path.exists(img_path):
                skipped_missing_file += 1
                continue

            # build samples
            if args.mode in ("pairs", "last_pair"):
                pairs = []
                for i in range(len(convs) - 1):
                    a = convs[i]
                    b = convs[i + 1]
                    if a.get("from") in ("human", "user") and b.get("from") in ("gpt", "assistant"):
                        q = _strip_image_token(a.get("value", ""))
                        r = _clean_text(b.get("value", ""))
                        if q and r:
                            pairs.append((q, r))

                if not pairs:
                    skipped_badpair += 1
                    continue

                if args.mode == "last_pair":
                    pairs = [pairs[-1]]

                for q, r in pairs:
                    prompt = q
                    if args.add_prefix:
                        prompt = "Answer the question based on the image.\n" + prompt
                    item = {"image": img, "prompt": prompt, "response": r, "task": "llava"}
                    w.write(json.dumps(item, ensure_ascii=False) + "\n")
                    written += 1

            elif args.mode == "flatten":
                # flatten multi-turn history into one prompt; response is last assistant
                # NOTE: this may create longer prompts; use larger max_length if needed.
                turns = []
                last_answer = None
                for c in convs:
                    role = c.get("from")
                    val = c.get("value", "")
                    if role in ("human", "user"):
                        turns.append("User: " + _strip_image_token(val))
                    else:
                        last_answer = _clean_text(val)
                        turns.append("Assistant: " + last_answer)

                if not last_answer:
                    skipped_badpair += 1
                    continue

                # remove last assistant from prompt
                prompt = "\n".join(turns[:-1]).strip()
                if args.add_prefix:
                    prompt = "Answer the question based on the image.\n" + prompt
                item = {"image": img, "prompt": prompt, "response": last_answer, "task": "llava_flatten"}
                w.write(json.dumps(item, ensure_ascii=False) + "\n")
                written += 1

    print("Done.")
    print("out_jsonl:", args.out_jsonl)
    print("written:", written)
    print("skipped_noimg:", skipped_noimg)
    print("skipped_badpair:", skipped_badpair)
    print("skipped_missing_file:", skipped_missing_file)

if __name__ == "__main__":
    main()
