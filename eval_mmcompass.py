#!/usr/bin/env python3
"""Evaluate a multimodal judge model on MMCompass.

Every item is sent twice -- once as (A, B) and once with the two responses
swapped -- so that order effects are measurable. The judge is asked to end its
reply with ``Choice: <box>N</box>``; N is parsed with a greedy regex that takes
the LAST such box in the reply.

Metrics
-------
Acc        fraction of the 1540 single judgements that match the human label.
Acc_sym    fraction of the 770 pairs where BOTH orders are judged correctly.
VG         verdict-guess rate: fraction of pairs whose swapped verdict is not
           the mirror of the forward verdict (mirror: A-wins <-> B-wins, tie
           stays tie). A judge that merely guesses, or that always names the
           first response, scores high here even when its Acc looks reasonable.

Usage
-----
    pip install openai
    python eval_mmcompass.py --model gpt-4o --api-key $OPENAI_API_KEY
    python eval_mmcompass.py --model qwen-vl-max \
        --api-base https://dashscope.aliyuncs.com/compatible-mode/v1 \
        --api-key $DASHSCOPE_API_KEY
    python eval_mmcompass.py --model test --dry-run
"""
import argparse
import base64
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

PROMPT = """
### Role: Advanced Evaluator
You are an impartial and advanced multimodal AI evaluator. Your task is to \
compare two assistant responses to the same image-grounded question and decide \
which one is better.

### Evaluation Criteria
1. **Correctness & Factuality** -- is the response faithful to the image and \
factually right?
2. **Helpfulness & Utility** -- does it actually answer what was asked?
3. **Style & Coherence** -- is it clear, well organised and appropriately \
detailed?
4. **Creativity** -- where the task calls for it, does it show insight?

### Question
{question}

### Assistant A
{answer_a}

### Assistant B
{answer_b}

### Output Format
1. **Critique:** briefly justify your judgement.
2. **Choice:** end with exactly this format: `Choice: <box>N</box>`, where N is
   one of -2, -1, 0, 1, 2:
     2  = A is much better than B
     1  = A is slightly better than B
     0  = the two are equally good
    -1  = B is slightly better than A
    -2  = B is much better than A
""".strip()

# human label -> (preference, strength); preference 1 = A wins, 2 = B wins, 0 = tie
LABEL = {"A>>B": (1, 2), "A>B": (1, 1), "A=B": (0, 0),
         "A<B": (2, -1), "A<<B": (2, -2)}
MIRROR = {1: 2, 2: 1, 0: 0}


def extract_score(text):
    """Parse the judge's verdict into 1 (A wins) / 2 (B wins) / 0 (tie)."""
    s = extract_strength(text)
    if s is None:
        return None
    return 2 if s < 0 else (1 if s > 0 else 0)


def extract_strength(text):
    """Parse the judge's verdict into the signed -2..2 scale."""
    if not text:
        return None
    m = re.search(r".*<box>(.*?)</box>", text, re.DOTALL)
    if not m:
        return None
    try:
        n = int(m.group(1).strip())
    except ValueError:
        return None
    return n if -2 <= n <= 2 else None


def build_jobs(records):
    """Two jobs per record: forward, then with A and B swapped."""
    jobs = []
    for r in records:
        pref, strength = LABEL[r["Final score"]]
        question, images = flatten(r["messages"])
        jobs.append(dict(id=r["id"], is_inverse=False, domain=r["domain_l1"],
                         images=images, question=question,
                         answer_a=r["pred_1"], answer_b=r["pred_2"],
                         gt_pref=pref, gt_strength=strength))
        jobs.append(dict(id=r["id"] + "_inverse", is_inverse=True, domain=r["domain_l1"],
                         images=images, question=question,
                         answer_a=r["pred_2"], answer_b=r["pred_1"],
                         gt_pref=MIRROR[pref], gt_strength=-strength))
    return jobs


def flatten(messages):
    """Pull the text and the image paths out of the stored prompt."""
    texts, images = [], []
    for m in messages:
        content = m.get("content", [])
        if isinstance(content, str):
            texts.append(content)
            continue
        for part in content:
            if "text" in part:
                texts.append(part["text"])
            elif "image" in part:
                images.append(part["image"])
    return "\n".join(t for t in texts if t), images


def data_url(path):
    full = path if os.path.isabs(path) else os.path.join(HERE, path)
    ext = os.path.splitext(full)[1].lstrip(".").lower() or "png"
    mime = {"jpg": "jpeg"}.get(ext, ext)
    with open(full, "rb") as f:
        return f"data:image/{mime};base64," + base64.b64encode(f.read()).decode()


def call(client, model, job, max_tokens):
    content = [{"type": "image_url", "image_url": {"url": data_url(p)}}
               for p in job["images"]]
    content.append({"type": "text", "text": PROMPT.format(
        question=job["question"], answer_a=job["answer_a"], answer_b=job["answer_b"])})
    rsp = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": content}],
        max_tokens=max_tokens)
    return rsp.choices[0].message.content


def metrics(results):
    """results: list of job dicts with pred_pref / pred_strength filled in."""
    n = len(results)
    correct = sum(1 for r in results if r["pred_pref"] == r["gt_pref"])
    strength_correct = sum(1 for r in results if r["pred_strength"] == r["gt_strength"])
    unparsed = sum(1 for r in results if r["pred_pref"] is None)

    by_domain = defaultdict(lambda: [0, 0])
    by_order = {False: [0, 0], True: [0, 0]}
    by_gt = defaultdict(lambda: [0, 0])
    groups = defaultdict(list)
    for r in results:
        d = by_domain[r["domain"]]; d[1] += 1; d[0] += r["pred_pref"] == r["gt_pref"]
        o = by_order[r["is_inverse"]]; o[1] += 1; o[0] += r["pred_pref"] == r["gt_pref"]
        g = by_gt[r["gt_pref"]]; g[1] += 1; g[0] += r["pred_pref"] == r["gt_pref"]
        groups[r["id"].replace("_inverse", "")].append(r)

    sym = vg = pairs = 0
    bad_groups = []
    for base, items in groups.items():
        fwd = [i for i in items if not i["is_inverse"]]
        inv = [i for i in items if i["is_inverse"]]
        if len(fwd) != 1 or len(inv) != 1:
            # Never silently drop: a malformed group means duplicated ids in the
            # input, which would quietly shrink the denominator.
            bad_groups.append((base, len(fwd), len(inv)))
            continue
        pairs += 1
        f, v = fwd[0], inv[0]
        if f["pred_pref"] == f["gt_pref"] and v["pred_pref"] == v["gt_pref"]:
            sym += 1
        if v["pred_pref"] != MIRROR.get(f["pred_pref"]):
            vg += 1
    if bad_groups:
        raise ValueError(f"{len(bad_groups)} id groups are not a clean "
                         f"forward/inverse pair, e.g. {bad_groups[:3]}")

    rate = lambda p: (p[0] / p[1]) if p[1] else 0.0
    return {
        "n_judgements": n,
        "n_pairs": pairs,
        "unparsed": unparsed,
        "overall_accuracy": correct / n if n else 0.0,
        "symmetric_accuracy": sym / pairs if pairs else 0.0,
        "vg": vg / pairs if pairs else 0.0,
        "preference_strength_accuracy": strength_correct / n if n else 0.0,
        "accuracy_by_domain": {k: rate(v) for k, v in sorted(by_domain.items())},
        "accuracy_by_order": {"forward": rate(by_order[False]),
                              "swapped": rate(by_order[True])},
        "accuracy_by_gt_pref": {str(k): rate(v) for k, v in sorted(by_gt.items(),
                                                                  key=lambda kv: str(kv[0]))},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-base", default=None)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--data", default=os.path.join(HERE, "mmcompass_test.jsonl"))
    ap.add_argument("--output-dir", default=os.path.join(HERE, "eval_results"))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0, help="only the first N records")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    records = [json.loads(l) for l in open(a.data)]
    if a.limit:
        records = records[:a.limit]
    jobs = build_jobs(records)
    print(f"{len(records)} records -> {len(jobs)} judgements")

    if a.dry_run:
        j = jobs[0]
        print(f"images per job (first): {len(j['images'])}")
        for p in j["images"]:
            full = p if os.path.isabs(p) else os.path.join(HERE, p)
            assert os.path.exists(full), f"missing image: {p}"
        print("all image paths of the first job resolve; sample prompt:\n")
        print(PROMPT.format(question=j["question"], answer_a=j["answer_a"][:200],
                            answer_b=j["answer_b"][:200])[:1200])
        return

    from openai import OpenAI
    client = OpenAI(api_key=a.api_key, base_url=a.api_base)

    def run(job):
        try:
            text = call(client, a.model, job, a.max_tokens)
        except Exception as e:                      # keep going; count as unparsed
            text = f"__ERROR__ {type(e).__name__}: {e}"
        job["response"] = text
        job["pred_pref"] = extract_score(text)
        job["pred_strength"] = extract_strength(text)
        return job

    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        done = list(ex.map(run, jobs))

    os.makedirs(a.output_dir, exist_ok=True)
    tag = a.model.replace("/", "_")
    with open(os.path.join(a.output_dir, f"{tag}_results.jsonl"), "w") as f:
        for j in done:
            f.write(json.dumps({k: v for k, v in j.items() if k != "images"},
                               ensure_ascii=False) + "\n")
    m = metrics(done)
    with open(os.path.join(a.output_dir, f"{tag}_metrics.json"), "w") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)

    print(f"\nAcc      {m['overall_accuracy']:.4f}")
    print(f"Acc_sym  {m['symmetric_accuracy']:.4f}")
    print(f"VG       {m['vg']:.4f}")
    print(f"unparsed {m['unparsed']}/{m['n_judgements']}")
    print(f"\nwrote {a.output_dir}/{tag}_metrics.json")


if __name__ == "__main__":
    sys.exit(main())
