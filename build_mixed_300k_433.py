import os
import json
import random
import argparse
from collections import Counter

from tqdm import tqdm
from PIL import Image
import io

import pyarrow.parquet as pq
import pyarrow.dataset as ds


# -------------------------
# Helpers
# -------------------------
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def is_bytes_like(x):
    return isinstance(x, (bytes, bytearray, memoryview))

def pick_first_pair_from_llava(convs):
    """
    LLaVA格式一般是:
    [{"from":"human","value":"...<image>..."},{"from":"gpt","value":"..."} , ...]
    我们取第一组 human->gpt 作为一条样本。
    """
    if not isinstance(convs, list) or len(convs) < 2:
        return None
    # 找到第一条 human，后面第一条 gpt
    h = None
    for i, m in enumerate(convs):
        if isinstance(m, dict) and m.get("from") in ("human", "user"):
            h = m.get("value", "")
            # 找后面的 assistant
            for j in range(i + 1, len(convs)):
                mm = convs[j]
                if isinstance(mm, dict) and mm.get("from") in ("gpt", "assistant"):
                    a = mm.get("value", "")
                    return (h, a)
            break
    return None

def clean_llava_prompt(p):
    # 训练时你一般会自己加 <image> 前缀，这里做轻量清理：把<image>替换成空
    if not isinstance(p, str):
        return ""
    return p.replace("<image>", "").strip()

def coco_caption_iter(coco_captions_json):
    """
    COCO captions_train2017.json:
    { "annotations": [ {"image_id":..., "caption":...}, ... ] }
    """
    with open(coco_captions_json, "r", encoding="utf-8") as f:
        obj = json.load(f)
    anns = obj.get("annotations", [])
    # 生成器：每次yield一条 (image_rel, prompt, response)
    for ann in anns:
        image_id = ann.get("image_id")
        cap = ann.get("caption", "")
        if image_id is None or not cap:
            continue
        # COCO命名：000000123456.jpg
        img_name = f"{int(image_id):012d}.jpg"
        image_rel = os.path.join("train2017", img_name)
        prompt = "Describe this image."
        response = cap.strip()
        yield (image_rel, prompt, response)

def llava_iter(llava_json_path):
    """
    llava_instruct_150k.json:
    [ { "image":"COCO_train2014_000000....jpg" or "000000....jpg" or "train2017/....jpg", "conversations":[...]} , ... ]
    实际不同版本会略有差异，这里尽量兼容。
    """
    with open(llava_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for item in data:
        if not isinstance(item, dict):
            continue
        img = item.get("image") or item.get("image_path")
        convs = item.get("conversations") or item.get("conversation")

        pair = pick_first_pair_from_llava(convs)
        if pair is None:
            continue

        prompt, resp = pair
        prompt = clean_llava_prompt(prompt)
        resp = (resp or "").strip()
        if not resp:
            continue

        # 兼容 image 字段：可能是 "train2017/xxx.jpg" 或 "xxx.jpg" 或 "COCO_train2014_....jpg"
        # 你现在图片在 COCO2017/train2017，因此最终统一成 "train2017/000000xxxxxx.jpg"
        image_rel = None
        if isinstance(img, str) and img:
            base = os.path.basename(img)
            # 如果是 COCO_train2014_000000123456.jpg 这种，取最后12位数字
            # 找出数字并取末尾12位
            digits = "".join([c for c in base if c.isdigit()])
            if len(digits) >= 12:
                img_name = digits[-12:] + ".jpg"
                image_rel = os.path.join("train2017", img_name)
            else:
                # 如果本身就是 000000xxxxxx.jpg
                if base.endswith(".jpg") and len(base) == 16 and base[:12].isdigit():
                    image_rel = os.path.join("train2017", base)
                else:
                    # 兜底：如果它就是 train2017/xxx.jpg
                    if "train2017" in img and base.endswith(".jpg"):
                        image_rel = os.path.join("train2017", base)

        if image_rel is None:
            continue

        yield (image_rel, prompt, resp)

import glob
import pyarrow.dataset as ds

def vqa_parquet_stream(parquet_dir):
    """
    只读取 train-*.parquet
    """

    train_files = sorted(
        glob.glob(os.path.join(parquet_dir, "train-*.parquet"))
    )

    if len(train_files) == 0:
        raise RuntimeError(
            f"[VQA] 没找到 train-*.parquet 文件，检查路径: {parquet_dir}"
        )

    print(f"[VQA] found {len(train_files)} train parquet files")

    dataset = ds.dataset(train_files, format="parquet")

    cols = dataset.schema.names
    print("[VQA] schema:", cols)

    # 自动找列名
    cand_question = ["question", "questions", "query"]
    cand_answers = ["answers", "answer", "label", "labels", "annotation"]
    cand_image = ["image", "image_bytes", "jpg", "png", "img"]

    qcol = next((c for c in cand_question if c in cols), None)
    acol = next((c for c in cand_answers if c in cols), None)
    icol = next((c for c in cand_image if c in cols), None)

    if qcol is None or acol is None or icol is None:
        raise RuntimeError(
            f"[VQA parquet] 找不到必要列。\n"
            f"schema={cols}\n"
            f"需要: question / answers / image 三类列"
        )

    scanner = dataset.scanner(columns=[qcol, acol, icol], batch_size=256)


    for rb in scanner.to_batches():
        qarr = rb.column(0).to_pylist()
        aarr = rb.column(1).to_pylist()
        iarr = rb.column(2).to_pylist()

        for q, a, im in zip(qarr, aarr, iarr):
            if not q:
                continue

            if isinstance(a, list) and len(a) > 0:
                resp = str(a[0]).strip()
            else:
                resp = str(a).strip()

            if not resp:
                continue

            yield (str(q).strip(), resp, im)


def materialize_vqa_image(im_field, image_root, out_mixed_dir, name_hint):
    """
    返回相对 image_root 的路径。
    - 如果 im_field 是 string path：直接用（如果存在）
    - 如果是 bytes/dict(bytes)：保存到 out_mixed_dir
    """
    # 1) path string
    if isinstance(im_field, str):
        p = im_field.strip()
        if not p:
            return None
        # 已经是 train2017/xxx.jpg or val2017/xxx.jpg or mixed_images/xxx.jpg
        cand = os.path.join(image_root, p)
        if os.path.exists(cand):
            return p
        # 可能是绝对路径
        if os.path.isabs(p) and os.path.exists(p):
            # 尝试转成相对
            try:
                rel = os.path.relpath(p, image_root)
                if not rel.startswith(".."):
                    return rel
            except Exception:
                pass
        return None

    # 2) dict like {"bytes":..., "path":...}
    if isinstance(im_field, dict):
        b = im_field.get("bytes") or im_field.get("data")
        if is_bytes_like(b):
            im_field = b
        else:
            # 有 path 也试一下
            p = im_field.get("path")
            if isinstance(p, str):
                return materialize_vqa_image(p, image_root, out_mixed_dir, name_hint)
            return None

    # 3) raw bytes
    if is_bytes_like(im_field):
        try:
            img = Image.open(io.BytesIO(im_field)).convert("RGB")
        except Exception:
            return None
        fname = f"vqa_{name_hint}.jpg"
        rel = os.path.join(os.path.basename(out_mixed_dir), fname)  # mixed_images/xxx.jpg
        abs_path = os.path.join(out_mixed_dir, fname)
        if not os.path.exists(abs_path):
            img.save(abs_path, quality=95)
        return rel

    return None


# -------------------------
# Main build
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_root", type=str, required=True, help="例如 /root/autodl-tmp/COCO2017")
    ap.add_argument("--coco_captions_json", type=str, required=True, help="captions_train2017.json")
    ap.add_argument("--llava_json", type=str, required=True, help="llava_instruct_150k.json")
    ap.add_argument("--vqa_parquet_dir", type=str, required=True, help="例如 /root/autodl-tmp/VQAv2/data (里面是 train-*.parquet)")
    ap.add_argument("--out_jsonl", type=str, required=True)
    ap.add_argument("--total", type=int, default=300000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--w_vqa", type=int, default=4)
    ap.add_argument("--w_coco", type=int, default=3)
    ap.add_argument("--w_llava", type=int, default=3)
    ap.add_argument("--flush_every", type=int, default=2000)
    args = ap.parse_args()

    random.seed(args.seed)

    # counts
    wsum = args.w_vqa + args.w_coco + args.w_llava
    n_vqa = args.total * args.w_vqa // wsum
    n_coco = args.total * args.w_coco // wsum
    n_llava = args.total - n_vqa - n_coco  # 防止整除误差
    print(f"[plan] total={args.total} (VQA:COCO:LLaVA={args.w_vqa}:{args.w_coco}:{args.w_llava})")
    print(f"[plan] n_vqa={n_vqa}, n_coco={n_coco}, n_llava={n_llava}")

    # ensure dirs
    out_dir = os.path.dirname(args.out_jsonl)
    ensure_dir(out_dir)
    mixed_img_dir = os.path.join(args.image_root, "mixed_images")
    ensure_dir(mixed_img_dir)

    # build a shuffled source schedule (length=total)
    schedule = (["vqa"] * n_vqa) + (["coco"] * n_coco) + (["llava"] * n_llava)
    random.shuffle(schedule)

    # init iterators
    coco_it = coco_caption_iter(args.coco_captions_json)
    llava_it = llava_iter(args.llava_json)
    vqa_it = vqa_parquet_stream(args.vqa_parquet_dir)

    counts = Counter()

    # write
    print(f"[write] -> {args.out_jsonl}")
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        pbar = tqdm(total=args.total, dynamic_ncols=True)
        for idx, src in enumerate(schedule):
            if src == "coco":
                try:
                    image_rel, prompt, resp = next(coco_it)
                except StopIteration:
                    # 兜底：如果COCO迭代完了，就跳到llava
                    src = "llava"
                else:
                    # 过滤不存在的图片
                    if not os.path.exists(os.path.join(args.image_root, image_rel)):
                        # 跳过并不计数，继续取下一条
                        continue
                    sample = {
                        "source": "coco",
                        "image": image_rel,
                        "prompt": prompt,
                        "response": resp,
                    }

            if src == "llava":
                got = False
                for _ in range(50):  # 避免少量坏样本卡死
                    try:
                        image_rel, prompt, resp = next(llava_it)
                    except StopIteration:
                        break
                    if os.path.exists(os.path.join(args.image_root, image_rel)):
                        sample = {
                            "source": "llava",
                            "image": image_rel,
                            "prompt": prompt,
                            "response": resp,
                        }
                        got = True
                        break
                if not got:
                    # 兜底：跳到coco
                    continue

            if src == "vqa":
                got = False
                for _ in range(50):
                    try:
                        q, a, im = next(vqa_it)
                    except StopIteration:
                        break

                    # 将 parquet 中图片字段转成可训练的相对路径
                    name_hint = f"{idx:08d}"
                    image_rel = materialize_vqa_image(im, args.image_root, mixed_img_dir, name_hint)
                    if image_rel is None:
                        continue
                    if not os.path.exists(os.path.join(args.image_root, image_rel)):
                        continue

                    prompt = "Answer the question based on the image.\n" + q
                    resp = a
                    sample = {
                        "source": "vqa",
                        "image": image_rel,
                        "prompt": prompt,
                        "response": resp,
                    }
                    got = True
                    break
                if not got:
                    # 兜底：跳过
                    continue

            # write jsonl
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            counts[sample["source"]] += 1

            if (counts.total() % args.flush_every) == 0:
                f.flush()
                pbar.set_postfix({
                    "vqa": counts["vqa"],
                    "coco": counts["coco"],
                    "llava": counts["llava"],
                })

            pbar.update(1)

            # 如果提前达到目标（因为continue会导致进度落后），这里检查
            if counts.total() >= args.total:
                break

        pbar.close()

    print("[done] counts:", dict(counts))
    print("[done] out_jsonl:", args.out_jsonl)
    print("[note] VQA如果是bytes已导出到:", mixed_img_dir)


if __name__ == "__main__":
    main()
