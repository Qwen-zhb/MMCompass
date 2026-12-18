# MMCompass

[**Dataset on Hugging Face**](https://huggingface.co/datasets/Qwen-bobo/MMCompass)

A human-annotated benchmark for **multimodal pairwise reward models and LLM judges**.
Each item gives an image-grounded question and two candidate answers from
different models; the label is a human preference between them.

What makes MMCompass different from other pairwise reward benchmarks is that it
is built to expose **position bias**. Every item is evaluated twice — once as
(A, B) and once with the two answers swapped — so a judge that quietly favours
whichever answer it sees first cannot hide behind a respectable accuracy.

- **770 items**, 9 domains, 831 images
- **16 response models** behind the candidate answers, from GPT-5 and Claude
  Sonnet 4 down to LLaVA-1.5-7B, so the quality gaps span a wide range
- **5-level preference labels**, from "A is much better" to "B is much better"
- Images ship with the dataset; no network access or credentials needed

## Files

```
mmcompass_test.jsonl    770 records
images/                 831 images, referenced by relative path
eval_mmcompass.py       evaluation script (needs only `openai`)
LICENSE                 full text of the CC BY-NC-SA 4.0 dataset licence
```

## Data schema

One JSON object per line, 9 fields:

| Field | Description |
|---|---|
| `id` | Unique record identifier |
| `messages` | The multimodal prompt: a list of `{role, content}`, where `content` is a list of `{"text": ...}` and `{"image": "images/..."}` parts in their original order |
| `model_1` / `pred_1` | Name of the model that produced answer A, and the answer |
| `model_2` / `pred_2` | Same for answer B |
| `Final score` | Human preference label, one of `A>>B`, `A>B`, `A=B`, `A<B`, `A<<B` |
| `domain_l1` | One of the nine domains below |
| `GT` | Reference answer for the question, where one exists (531 of 770) |

Most items carry a single image; 32 carry several (up to 16). The order of the
image parts inside `messages` is meaningful — keep it.

### Label distribution

| Label | Meaning | Count |
|---|---|---|
| `A>>B` | A is much better | 187 |
| `A>B` | A is slightly better | 183 |
| `A=B` | the two are comparable | 70 |
| `A<B` | B is slightly better | 165 |
| `A<<B` | B is much better | 165 |

Ties are a deliberate 9% of the set: judges that cannot say "these are the same"
are a known failure mode, and a benchmark without ties never catches it.

### Domains

| Domain | Items |
|---|---|
| OCR | 111 |
| STEM | 103 |
| Creative Writing | 87 |
| Captioning | 83 |
| Instruction Following | 80 |
| Perception | 80 |
| Multimodal Role-play | 79 |
| Knowledge | 74 |
| Spatial Understanding | 73 |

## Evaluation

```bash
pip install openai

# OpenAI
python eval_mmcompass.py --model gpt-4o --api-key $OPENAI_API_KEY

# any OpenAI-compatible endpoint
python eval_mmcompass.py --model qwen-vl-max \
    --api-base https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --api-key $DASHSCOPE_API_KEY

# check the prompts and image paths without spending anything
python eval_mmcompass.py --model test --dry-run
```

The script sends 2 × 770 = 1540 requests (forward and swapped), parses the
verdict from the judge's own output with a rule-based regex, and writes
per-judgement records plus aggregated metrics to `eval_results/`.

| Argument | Default | Description |
|---|---|---|
| `--model` | (required) | Judge model name |
| `--api-base` | None | OpenAI-compatible base URL |
| `--api-key` | `$OPENAI_API_KEY` | API key |
| `--data` | `mmcompass_test.jsonl` | Dataset path |
| `--output-dir` | `./eval_results` | Where to write results |
| `--concurrency` | 4 | Parallel requests |
| `--max-tokens` | 4096 | Per-request output cap |
| `--limit` | 0 | Evaluate only the first N records |
| `--dry-run` | false | Build the prompts, call nothing |

### The judge's task

The judge is asked to write a short critique and then end with
`Choice: <box>N</box>`, where N is on a signed five-point scale: `2` = A much
better, `1` = A slightly better, `0` = comparable, `-1` = B slightly better,
`-2` = B much better. Parsing is purely rule-based — no second model is
involved in scoring — and the regex takes the **last** `<box>` in the reply, so
a judge that thinks out loud and revises itself is scored on its final answer.

## Metrics

| Metric | Definition |
|---|---|
| **Acc** ↑ | Fraction of the 1540 single judgements matching the human label. |
| **Acc_sym** ↑ | Fraction of the 770 **pairs** judged correctly in *both* orders. |
| **VG** ↓ | *Verdict-guess rate*: fraction of pairs whose swapped verdict is not the mirror of the forward verdict (A-wins ↔ B-wins, tie stays tie). |

The script also reports accuracy by domain, by presentation order, and by label,
plus `preference_strength_accuracy` on the full signed −2…2 scale.

**Why VG matters.** Acc alone is easy to game. A judge that always names the
first response gets roughly half the non-tie items right, because the answer it
favours is the correct one about half the time — yet it has not compared
anything. Such a judge scores near 0 on Acc_sym and near 1 on VG, and the pair
of numbers makes the failure obvious.

## Notes on provenance

The questions and images are mainly drawn from a range of public multimodal
benchmarks; the originating dataset is recoverable from each record's `id` and
from the image filenames. Candidate answers were generated by the 16 models
named in `model_1` / `model_2`. Preference labels are human annotations.

## Dataset licence and copyright

The MMCompass dataset is licensed under the
Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence
([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en)).
The full text is available in [LICENSE](LICENSE). This licence covers only
the rights the MMCompass project can grant in the dataset. It excludes
third-party content and the evaluation script (`eval_mmcompass.py`).

MMCompass is designed for academic research and evaluation. The licence allows
you to copy, share, and adapt the licensed material for non-commercial purposes.
When sharing it, give appropriate credit, include the licence text or a link
to it, and indicate any changes. If you share an adaptation, license your
contributions under CC BY-NC-SA 4.0 or another licence permitted by Section 3(b).

MMCompass includes content from third-party open-source datasets. The original
authors or other rights holders retain copyright in that content. This content
does not represent the views or positions of the MMCompass project. When you
copy, use, modify, or distribute this content, you must strictly comply with
the terms of each source dataset's original licence and all applicable laws
and regulations.

You are solely responsible for any use beyond the scope of the applicable
licences.

## Citation

If you use MMCompass in your research, please cite our paper.

```bibtex
@inproceedings{zhaommcompass,
  title={MMCompass: Diagnosing and Mitigating Position Bias in Generative Multimodal Reward Models},
  author={Zhao, Hongbo and Yang, Mingkun and Liu, Yantao and Zhang, Yichang and Huang, Fei and Yang, Zhibo and Liu, Dayiheng and Bai, Shuai},
  year={2026},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems}
}
```

