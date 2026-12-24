# RESULTS — form answers (all numbers measured, raw outputs in results/)

## Data inspection
- 4,445 labelled training images, 486 test images, 1,318 unique labels
  (case-sensitive; e.g. "Napa"/"napa", "nexe"/"Nexe" both occur — label
  case is inconsistent, so exact-match is reported case-insensitively).
- No duplicate image hashes within train; zero hash overlap train/test.
- Labels include strengths ("Clavusef 500", "Dexter 60") and non-medicine
  words ("Tablet" ×134, "Injection", "Diet", "Capsule") — the lexicon is
  not a clean medicine list, which matters for dangerous-error counting.
- A test-label CSV was present inside the provided zip. It was NOT used
  for training, tuning or threshold choice; only its existence is noted.
  All tuning used a 500-image validation hold-out (seed 42) from train;
  the validation lexicon came from the 3,945-image training split only
  (79.2% of validation labels appear in it, so lexicon correction has a
  hard ceiling on validation that the full lexicon will not have on test).

## Task 1 — model comparison (validation)
Approaches: (A) RapidOCR PP-OCR open-weight zero-shot; (B) CRNN
(CNN+BiLSTM+CTC) trained from scratch on the training split, 28 epochs,
best checkpoint epoch 24; each ± lexicon correction (fuzzy snap to
nearest lexicon entry above a similarity threshold).

Same 200 validation images, raw: RapidOCR exact 9.5%, CER 0.623,
dangerous 1.0%. CRNN exact 56.0%, CER 0.154, dangerous 8.0%.
Full 500 validation, CRNN raw: exact 58.4%, CER 0.141, dangerous 5.6%.
With lexicon threshold 90: exact 63.6%, CER 0.134, dangerous 6.8%.
Threshold sweep (500): 95→59.0%/5.8% dangerous; 90→63.6%/6.8%;
85→66.6%/9.0%; 80→70.4%/11.0%; 70→73.4%/17.8%.

Chosen: CRNN + lexicon threshold 90. Why: generic OCR is far worse on
this handwriting; lexicon snapping buys exact-match but converts
harmless misspellings into different real medicines, so the threshold
is set where exact-match gains are large (+5.2 pts) while dangerous
errors rise only +1.2 pts. Lower thresholds keep raising exact-match
but dangerous errors explode — rejected on the asymmetric-cost brief.

Trust: exact-match ±~2.2 pts (500 samples, binomial). CER and dangerous
rates are same-sample estimates. Validation labels absent from the
split lexicon (20.8%) cap correction gains, so test performance with
the full lexicon may differ. Case-inconsistent labels mean
case-sensitive scoring would be lower; unknown which the grader uses.

Deliverable: `python predict.py --images <DIR> --lexicon <FILE> --out
preds.csv` → columns filename,prediction; preds.csv has 486 test rows,
no empty predictions. Inference: 486 images in ~15 s CPU.

## Task 2 — RL environment, reward, gaming, is RL worth it?
Environment (reward_env.py): state = image crop (+ OCR hypothesis),
action = emit a string or ABSTAIN, one-step episode (contextual bandit;
fine-tune by sampling decodings and policy-gradient / reward-weighted
SFT, e.g. RLOO/GRPO-style, with KL penalty to the SFT/CTC model).
Reward: exact +1; different valid medicine −5; non-lexicon wrong
−0.5·CER; abstain −0.2. No credit for lexicon membership or length —
those are the gaming channels.

Gaming attempts measured on validation: always predict most frequent
label "Tablet": exact 1.8%, dangerous 98.2%, mean reward −4.89.
Always "Napa": −4.80. Always abstain: −0.20 (beats reckless models —
hence an exact-match floor is needed alongside reward). Aggressive
lexicon snapping (threshold 70) raises exact to 73.4% but mean reward
falls to −0.18 from +0.25 raw — the reward correctly punishes the
dangerous-error trade. RapidOCR+lexicon70: reward −0.50 vs −0.15 raw.

Is RL worth running? Evidence: chosen system mean reward +0.243
(threshold 90) vs +0.246 raw CRNN and −0.20 abstain; headroom exists
(exact 63.6%, dangerous 6.8% — each dangerous error costs 5 exact
hits). A policy that learns when to abstain / not snap could gain
reward without more OCR accuracy: e.g. converting half the dangerous
errors to abstentions would add ~+0.16 mean reward. But RL on 3,945
images risks reward overfitting to lexicon quirks; cheaper first steps
are threshold/abstention calibration and more SFT data. Verdict: worth
a small, KL-regularised run only after calibration, with dangerous
rate as a hard guardrail metric, not reward alone.
Fine-tuning plan: sample k=8 decodings/image at temperature 0.7 from a
seq2seq/CTC-decoder policy, reward as above, RLOO baseline, KL 0.05,
lr 1e-5, 2–3 epochs over train split, eval on untouched validation
every 200 steps, stop if dangerous rate rises.

## Task 3
See task3_draft.md (~300 words).

## If I had 5 more hours
Fine-tune an open-weight handwriting model (TrOCR) and ensemble with
the CRNN; beam-search decoding constrained by the lexicon trie instead
of post-hoc fuzzy snapping; confidence-based abstention calibrated on
validation; more epochs/augmentation and a second seed to check
variance; error analysis by label frequency and strength suffixes.

## Time spent / compute / AI tools (declare truthfully)
Time: form option "3–5 hours" (wall-clock including ~55 min CPU
training). Compute: local CPU VM, 4 cores, no GPU, no paid APIs.
AI tools: Muse AI assistant used for coding, analysis and drafting;
all metrics from actual runs saved in results/; candidate must be able
to explain and rerun the pipeline live (train_crnn.py, predict.py).
