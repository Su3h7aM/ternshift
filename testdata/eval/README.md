# Task evaluation fixtures

`poscomp.jsonl` holds 32 selected POSCOMP items copied from
[maritaca-ai/poscomp](https://huggingface.co/datasets/maritaca-ai/poscomp) at
pinned revision `9bdc9e19`, licensed CC BY 4.0. Published by Almeida et al.,
*PoETa v2: Toward More Robust Evaluation of Large Language Models in
Portuguese*, IEEE Access 13, 214180–214200 (2025). SHA-256:
`f173bed78b345216df23e0f3d3705be2b735a8af03ec6ca7810ea53d6c03260d`.

`selection.json` lists the fixed item IDs and strata; it is original data
written for this repository under the MIT license. SHA-256:
`60a94ebb33638c66ab48ec4d5250990113358f69d885c8727d9ca9405eef556d`.
ENEM items ([maritaca-ai/enem](https://huggingface.co/datasets/maritaca-ai/enem),
Apache 2.0; Pires et al., arXiv 2311.14169, and Nunes et al., arXiv 2303.17003)
are downloaded at run time and are not committed here.

Eligible items have a valid label, a question and five nonempty options within
2,200 characters. They are ranked by `SHA256("ternshift-task-eval-v1:" + id)`:
four per ENEM domain and year, where each natural sciences group takes its first
fully described image item as the fourth, and for POSCOMP five mathematics, six
computer fundamentals and five technology items per year. `--quick` uses the
first of each group. With 80 exam items, only a net change of about 10 to 18
percentage points is detectable at 80% power, so read a small change as noise.
