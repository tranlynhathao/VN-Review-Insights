# VN Review Insights

**Non-commercial, for research only.**

Paste or drop Vietnamese product reviews and see, for each aspect such as battery, price or delivery, who praises it and who complains, in the customers' own words. The model runs in your browser and the text stays on your machine.

**Live demo:** https://tranlynhathao.github.io/VN-Review-Insights/

<p align="center"><img src="docs/img/demo.png" width="830" alt="The page in Vietnamese, one screen: on the left a table of ten aspects with complaint bars to the left of an axis and praise bars to the right, each with the words customers used; on the right the sixteen sample reviews with the clauses that were read tinted and named."></p>

The sixteen sample reviews are read in advance with the same model, so the page shows them at once. Your own text needs the model, 150.6 MB fetched once.

## How it works

<p align="center"><picture><source media="(max-width: 600px)" srcset="docs/diagrams/method-narrow.svg"><img src="docs/diagrams/method.svg" width="830" alt="Training, done once: two research-only review sets about phones and clothing train a word tagger built on electra-base-vn on a GPU, also with rewritten text; it is exported as 8-bit ONNX, cut into parts with a SHA-256 each. In your browser: your reviews are cut into words, the tagger gives each word an aspect and praise or complaint, the customer's own words are quoted, and a summary counts praise and complaints for each aspect."></picture></p>

A word tagger fine-tuned from [electra-base-vn](https://huggingface.co/NlpHUST/electra-base-vn) marks each word with an aspect and praise, neutral or complaint. It is stored with 8-bit weights and cut into parts of at most 45 MB, each checked against its SHA-256.

## Results

Test split, opened once, after the model and every choice were fixed on the development split. Micro F1 of (aspect, sentiment) pairs per review, with 95% bootstrap intervals. These scores come from native ONNX Runtime (`eval/final_test.json`).

| Method | Phone reviews (2,224) | Clothing reviews (998) |
|---|---|---|
| Keywords and sentiment words | 0.583 [0.571, 0.595] | 0.582 [0.564, 0.601] |
| TF-IDF and logistic regression | 0.734 [0.723, 0.745] | 0.751 [0.734, 0.768] |
| Word tagger (served) | **0.819 [0.811, 0.827]** | **0.835 [0.821, 0.848]** |

The tagger minus TF-IDF, paired: 0.085 [0.075, 0.094] on phones, 0.083 [0.070, 0.097] on clothing.

| Method | Phone, quoted span F1 | Clothing, quoted span F1 | Phone, macro pair F1 | Clothing, macro pair F1 |
|---|---|---|---|---|
| Keywords and sentiment words | 0.343 | 0.276 | 0.408 | 0.350 |
| TF-IDF and logistic regression | 0.500 | 0.459 | 0.466 | 0.476 |
| Word tagger (served) | 0.631 | 0.652 | 0.574 | 0.693 |

A quoted span counts when it overlaps the labelled one with IoU of at least 0.5. Macro F1 gives every aspect and sentiment the same weight. It is far below micro F1, so rare kinds of remark are read much worse than common ones.

**Change of domain is weak.** Scored on the four aspects both datasets share:

| Trained on, scored on | Word tagger | TF-IDF |
|---|---|---|
| phones, clothing | 0.633 | 0.496 |
| clothing, phones | 0.518 | 0.422 |

**Three random seeds** of the served setup, mean and standard deviation of pair F1: 0.825 ± 0.005 on phones, 0.835 ± 0.001 on clothing. The page serves seed 0, fixed before training.

**A small open language model** given one instruction and no worked examples (Qwen3 4B instruct, run locally), on 100 test reviews of each domain. "Higher" or "lower" is written only when the paired 95% interval leaves zero out, else "inconclusive".

| Domain, measure | Qwen3 4B | Tagger minus Qwen3 | TF-IDF minus Qwen3 |
|---|---|---|---|
| phones, pair | 0.685 [0.628, 0.740] | 0.112 [0.059, 0.168], higher | 0.037 [-0.025, 0.098], inconclusive |
| phones, span | 0.453 [0.391, 0.516] | 0.134 [0.072, 0.198], higher | -0.007 [-0.087, 0.072], inconclusive |
| clothing, pair | 0.619 [0.563, 0.673] | 0.210 [0.161, 0.260], higher | 0.157 [0.103, 0.211], higher |
| clothing, span | 0.391 [0.326, 0.452] | 0.222 [0.155, 0.289], higher | 0.115 [0.034, 0.197], higher |

**In the browser.** WebAssembly runs the 8-bit weights on other kernels than native ONNX Runtime, so the browser was measured on the development split: pair F1 0.832 on phones and 0.844 on clothing, against 0.827 and 0.844 natively (`eval/browser_dev.json`). The two do not mark every span alike: they share 75% of spans.

**Typing without accents** costs a little. On the development split, 8-bit natively: phones 0.827 as written, 0.773 without accents, 0.826 with short forms, 0.799 with typos; clothing 0.844, 0.802, 0.843, 0.820 (`eval/dev_neural.json`).

**Lines that are no product review.** A tagger always finds something to tag: it called "asdf qwer zxcv" a complaint about speed. The page now leaves a line unjudged when more than one word in five is one it hardly met while learning, and lists those lines. The rule was chosen on 36 made-up lines and scored once on 36 others about food, hotels, films, news, small talk and nonsense: 28 of them were judged before, 7 with the rule. It also leaves out 34 of the 3,222 test reviews, about 1% (`eval/odd_lines.json`, `scripts/known_words.py`). The F1 scores above are without the rule.

## Speed

Chromium on an M1 laptop with 16 GB, one WebAssembly thread, 200 development reviews (100 per domain), two runs (`scripts/measure_speed.mjs`): the model opened in 1.7 to 1.9 s with its files served from the same machine, so without download time, and read 3.7 to 3.8 reviews a second. The page kept drawing while it read (longest pause between frames 135 ms). Other work was running on the laptop, so an idle machine may be faster.

## Data

| Dataset | Domain | Terms read at the source | Reviews published | Kept after removing repeats (train / dev / test) | Sampled training reviews with a wrong or missing label |
|---|---|---|---|---|---|
| UIT-ViSD4SA | phones | no licence file; the paper says freely available for research | 11,122 | 7,767 / 1,111 / 2,224 | 5 of 50 |
| ViCloABSA | clothing | research only, no commercial use | 7,000 | 4,991 / 999 / 998 | 6 of 50 |

The restaurant and hotel sets of VLSP 2018 are not used: the organisers ask for a signed user agreement. The published ViSD4SA split is a new random split of the reviews in UIT-ViSFD, so the two must not be mixed: most of its test reviews are training or dev reviews in ViSFD.

## Limits

- The two datasets cover phones and clothing. Other products will be read worse.
- Some lines that are not product reviews are still judged, mostly about hotels and films: 7 of 36 in the test above.
- One pass over 50 sampled reviews per dataset, not checked a second time, found a wrong or missing label in 5 (phones) and 6 (clothing) (`eval/label_audit.json`).
- A second, comment-level annotation of the same phone reviews gives the identical set of pairs for only 46.8% of them (`eval/data.json`). Part of any model's error against these labels is disagreement between labellers.
- One tag per word is enough for this data: the true dev labels, turned into tags and back, score 1.000 (phones) and 0.999 (clothing) on pair F1 (`eval/ceiling.json`).
- A few reviews are near copies across splits: 4 of 2,224 phone test reviews and 3 of 998 clothing test reviews resemble a training review (character 5-gram Jaccard ≥ 0.8). They are left in.
- Rewritten text (no accents, short forms, typos) is produced by rules, not collected from people.

## Run

```sh
python3 -m http.server -d web 8821          # the page, no build step
npm ci && npm test && npm run test:browser  # tests; npm ci also fills web/vendor
node scripts/precompute_samples.mjs         # after changing the model or a sample review
node scripts/screenshots.mjs                # the pictures in docs/img
pip install -r requirements.txt
python scripts/prepare_data.py              # needs the datasets under data/raw (or $B1_DATA/raw)
python scripts/baselines.py
python scripts/make_gpu_package.py          # code and train/dev reviews for a GPU host; then python run.py there
python scripts/dev_eval.py --run name=<run dir>   # float32 and 8-bit ONNX on the development split
node scripts/pack_model.mjs tagger <onnx dir>     # put an exported tagger in the page, in parts with SHA-256
```

To measure an export in the browser before serving it: `python scripts/try_in_browser.py <onnx dir> --dev 0`, `node tests/tagger.mjs`, then `python scripts/try_in_browser.py --score`. `scripts/final_eval.py` scores the test split once and refuses to run again.

## Licences

**The model weights are non-commercial, for research only.** They are learnt from UIT-ViSD4SA (freely available for research, says its paper) and ViCloABSA (research only, no commercial use). The same holds for the saved results of the sample reviews in `web/data`.

The source code is under Apache-2.0 (`LICENSE`), which does not apply to the weights. The base model, `NlpHUST/electra-base-vn`, is Apache-2.0. `NOTICE` gives the pinned revision and the full list.

## Sources

No dataset text is in this repository; the sample reviews on the page were written for the page.

- [UIT-ViSD4SA](https://github.com/kimkim00/UIT-ViSD4SA): no licence file.
- [ViCloABSA](https://github.com/quochungvnu24/ViCloABSA): no commercial use.
- [UIT-ViSFD](https://github.com/LuongPhan/UIT-ViSFD): research purposes; used only to measure agreement between annotations.
- Reddit Sans font: SIL Open Font License (`web/fonts/OFL-RedditSans.txt`).
- [electra-base-vn](https://huggingface.co/NlpHUST/electra-base-vn): Apache-2.0.
- The Be Vietnam Pro and Dela Gothic One files in `web/fonts` are not used by the page; SIL Open Font License (`web/fonts/OFL.txt`, `web/fonts/OFL-DelaGothicOne.txt`).
