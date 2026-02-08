# python build_mixed_jsonl.py \
#   --coco_jsonl /root/autodl-tmp/dataset_sft/coco_captions_train2017.jsonl \
#   --vqav2_arrow_dir /root/autodl-tmp/vqa_datasetloader \
#   --image_out_root /root/autodl-tmp/mixed_images \
#   --out_jsonl /root/autodl-tmp/dataset_sft/mixed_vqa_caption_7_3.jsonl \
#   --ratio_vqa 0.7 \
#   --num_total 200000 \
#   --filter_yesno --yesno_keep_prob 0.3
import os
import io
import glob
import json
import random
import hashlib
import argparse
from typing import Any, Dict, Optional, Iterable

from PIL import Image
import pyarrow as pa
import pyarrow.ipc as ipc


# -------------------------
# helpers
# -------------------------

def _pick_first_existing(d: dict, keys: list):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _hash_bytes(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()[:16]


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _is_yesno(ans: str) -> bool:
    a = ans.strip().lower()
    return a == "yes" or a == "no"


def _extract_vqav2_answer(ex: dict, rng: random.Random) -> str:
    # 1) VQAv2 standard: answers = list[dict(answer=...)] (len=10)
    if "answers" in ex and ex["answers"] is not None:
        ans_list = ex["answers"]
        if isinstance(ans_list, list) and len(ans_list) > 0:
            chosen = rng.choice(ans_list)
            if isinstance(chosen, dict):
                for kk in ["answer", "text", "label"]:
                    if kk in chosen and chosen[kk] is not None:
                        return str(chosen[kk]).strip()
                return str(chosen).strip()
            return str(chosen).strip()
        if isinstance(ans_list, str):
            return ans_list.strip()

    # 2) common flattened fields
    for k in ["multiple_choice_answer", "best_answer", "answer_text", "final_answer", "mc_answer"]:
        if k in ex and ex[k] is not None:
            return str(ex[k]).strip()

    # 3) fallbacks
    raw = _pick_first_existing(ex, ["answer", "response", "label", "target"])
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, list):
        return str(raw[0]).strip() if len(raw) > 0 else ""
    if isinstance(raw, dict):
        for kk in ["answer", "text", "label"]:
            if kk in raw and raw[kk] is not None:
                v = raw[kk]
                if isinstance(v, list):
                    return str(v[0]).strip() if len(v) > 0 else ""
                return str(v).strip()
        return str(raw).strip()
    return str(raw).strip()


def _decode_image_to_pil(x) -> Image.Image:
    """Only used as a fallback when image is NOT bytes-like."""
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    if isinstance(x, (bytes, bytearray)):
        return Image.open(io.BytesIO(x)).convert("RGB")
    if isinstance(x, memoryview):
        return Image.open(io.BytesIO(x.tobytes())).convert("RGB")
    if isinstance(x, dict):
        for k in ["bytes", "data", "array", "image", "buffer"]:
            if k in x and x[k] is not None:
                v = x[k]
                if isinstance(v, Image.Image):
                    return v.convert("RGB")
                if isinstance(v, memoryview):
                    return Image.open(io.BytesIO(v.tobytes())).convert("RGB")
                if isinstance(v, (bytes, bytearray)):
                    return Image.open(io.BytesIO(v)).convert("RGB")
        if "path" in x and x["path"] and os.path.exists(x["path"]):
            return Image.open(x["path"]).convert("RGB")
    if isinstance(x, str) and os.path.exists(x):
        return Image.open(x).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(x)}")


def _maybe_get_image_bytes(img_obj) -> Optional[bytes]:
    """
    Try return compressed bytes directly (fast path).
    Many parquet/arrow datasets store encoded JPEG/PNG bytes already.
    """
    if isinstance(img_obj, (bytes, bytearray)):
        return bytes(img_obj)
    if isinstance(img_obj, memoryview):
        return img_obj.tobytes()
    if isinstance(img_obj, dict):
        for k in ["bytes", "data", "buffer", "image"]:
            v = img_obj.get(k, None)
            if v is None:
                continue
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
            if isinstance(v, memoryview):
                return v.tobytes()
    return None


def _arrow_record_batches(fp: str) -> Iterable[pa.RecordBatch]:
    """
    Stream arrow batches (no read_all, no full to_pylist).
    Supports file reader and stream reader.
    """
    with pa.memory_map(fp, "r") as source:
        try:
            reader = ipc.RecordBatchFileReader(source)
            for i in range(reader.num_record_batches):
                yield reader.get_batch(i)
            return
        except pa.ArrowInvalid:
            pass

    with pa.memory_map(fp, "r") as source:
        reader = ipc.RecordBatchStreamReader(source)
        for batch in reader:
            yield batch


# -------------------------
# main
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco_jsonl", type=str, required=True)
    ap.add_argument("--vqav2_arrow_dir", type=str, required=True)
    ap.add_argument("--out_jsonl", type=str, required=True)
    ap.add_argument("--image_out_root", type=str, required=True)

    ap.add_argument("--ratio_vqa", type=float, default=0.7)
    ap.add_argument("--num_total", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--filter_yesno", action="store_true")
    ap.add_argument("--yesno_keep_prob", type=float, default=0.3)

    ap.add_argument("--progress_every", type=int, default=5000)

    args = ap.parse_args()
    rng = random.Random(args.seed)

    # load coco items (one-time)
    coco_items = []
    with open(args.coco_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "image" in obj and "prompt" in obj and "response" in obj:
                coco_items.append(obj)
    if not coco_items:
        raise RuntimeError("No COCO items found.")

    arrow_files = sorted(glob.glob(os.path.join(args.vqav2_arrow_dir, "*.arrow")))
    if not arrow_files:
        raise RuntimeError(f"No *.arrow in {args.vqav2_arrow_dir}")

    _ensure_dir(os.path.dirname(args.out_jsonl) or ".")
    vqa_img_dir = os.path.join(args.image_out_root, "vqa")
    _ensure_dir(vqa_img_dir)

    # targets
    target_vqa = int(args.num_total * args.ratio_vqa)
    target_cap = args.num_total - target_vqa

    # write output
    written = 0
    written_vqa = 0
    written_cap = 0

    # We'll stream VQA from arrow shards sequentially (fast),
    # and insert COCO captions as needed to meet target ratio.
    arrow_order = arrow_files[:]
    rng.shuffle(arrow_order)
    arrow_idx = 0

    def write_caption(fw):
        nonlocal written, written_cap
        obj = rng.choice(coco_items)
        item = {"image": obj["image"], "prompt": obj["prompt"], "response": obj["response"], "task": "caption"}
        fw.write(json.dumps(item, ensure_ascii=False) + "\n")
        written += 1
        written_cap += 1

    def try_write_vqa_from_ex(fw, ex: dict) -> bool:
        nonlocal written, written_vqa

        question = _pick_first_existing(ex, ["question", "query", "prompt", "text"])
        if question is None:
            return False

        answer = _extract_vqav2_answer(ex, rng).strip()
        if answer == "":
            return False

        if args.filter_yesno and _is_yesno(answer):
            if rng.random() > args.yesno_keep_prob:
                return False

        img_obj = _pick_first_existing(ex, ["image", "img", "pixel_values", "jpg", "png"])
        if img_obj is None:
            return False

        # FAST PATH: bytes directly
        b = _maybe_get_image_bytes(img_obj)
        if b is not None:
            sha = _hash_bytes(b)
            rel = os.path.join(os.path.basename(args.image_out_root), "vqa", f"{sha}.jpg").replace("\\", "/")
            abs_path = os.path.join(vqa_img_dir, f"{sha}.jpg")
            if not os.path.exists(abs_path):
                with open(abs_path, "wb") as wf:
                    wf.write(b)
        else:
            # SLOW fallback: decode + save
            img = _decode_image_to_pil(img_obj)
            raw = img.tobytes()
            sha = _hash_bytes(raw[: min(len(raw), 2_000_000)])
            rel = os.path.join(os.path.basename(args.image_out_root), "vqa", f"{sha}.jpg").replace("\\", "/")
            abs_path = os.path.join(vqa_img_dir, f"{sha}.jpg")
            if not os.path.exists(abs_path):
                img.save(abs_path, format="JPEG", quality=95, subsampling=0)

        item = {"image": rel, "prompt": str(question), "response": answer, "task": "vqa"}
        fw.write(json.dumps(item, ensure_ascii=False) + "\n")
        written += 1
        written_vqa += 1
        return True

    with open(args.out_jsonl, "w", encoding="utf-8") as fw:
        # main loop: keep producing until reached totals
        while written < args.num_total:
            # decide whether next should be vqa or caption to hit exact targets
            need_vqa = (written_vqa < target_vqa)
            need_cap = (written_cap < target_cap)

            # if one side already complete, force the other
            if not need_vqa and need_cap:
                write_caption(fw)
                continue
            if need_vqa and not need_cap:
                # force vqa: keep scanning until we write one
                pass
            else:
                # both needed: choose based on remaining quota
                rem_vqa = target_vqa - written_vqa
                rem_cap = target_cap - written_cap
                # choose proportional to remaining to keep stable ratio
                if rng.random() < (rem_vqa / (rem_vqa + rem_cap)):
                    pass  # go vqa
                else:
                    write_caption(fw)
                    continue

            # produce one VQA by streaming shards (fast)
            wrote_one = False
            while not wrote_one:
                if arrow_idx >= len(arrow_order):
                    arrow_order = arrow_files[:]
                    rng.shuffle(arrow_order)
                    arrow_idx = 0

                fp = arrow_order[arrow_idx]
                arrow_idx += 1

                for batch in _arrow_record_batches(fp):
                    # batch -> minimal python conversion (only this batch)
                    rows = batch.to_pylist()
                    rng.shuffle(rows)  # cheap-ish, improves variety
                    for ex in rows:
                        if try_write_vqa_from_ex(fw, ex):
                            wrote_one = True
                            break
                    if wrote_one:
                        break

            if written % args.progress_every == 0 and written > 0:
                print(f"[write] {written}/{args.num_total} (vqa={written_vqa}, cap={written_cap})")

    print("Done.")
    print("out_jsonl:", args.out_jsonl)
    print("vqa images:", vqa_img_dir)


if __name__ == "__main__":
    main()
