# Handwritten medicine-name reading — Biz-Tech Analytics assessment

Reads one handwritten medicine name per image crop. Chosen approach: a
CRNN (CNN + BiLSTM + CTC) trained from scratch on the provided training
data, plus high-threshold lexicon correction. Compared against
RapidOCR (PP-OCR, open-weight, zero-shot). See RESULTS.md for numbers.

## Reproduce predictions
```bash
pip install -r requirements.txt
python predict.py --images <DIR> --lexicon lexicon.txt --out preds.csv
```
Writes `preds.csv` with columns `filename,prediction`. Weights:
`crnn_best.pt` (13 MB). `--lex-threshold 101` disables lexicon
correction; default 90 (chosen on validation, see RESULTS.md).

## Reproduce training
Dataset is not redistributed here. With the provided dataset unzipped at
`hidden/data/Dataset/` (Train_Set/, Train_Label.csv, Test_Set_500/):
```bash
python train_crnn.py        # 28 epochs, CPU, ~55 min on 4 cores
python evaluate.py results/crnn_val_ep24.csv
python reward_env.py        # reward + gaming-strategy simulation
```
Validation: random 500-image hold-out from the 4,445 training images
(seed 42); training used the remaining 3,945. The validation lexicon was
built from the training split only (1,216 names) to avoid leakage; the
shipped `lexicon.txt` is the 1,318 unique training labels.

## Files
- `predict.py` — inference, exact interface from the brief
- `train_crnn.py` — training (ink-crop, resize 192×48, augmentation, CTC)
- `evaluate.py` — exact-match / CER / dangerous-error metrics
- `reward_env.py` — Task 2 RL environment, reward, gaming simulation
- `preds.csv` — predictions for the 486 test images
- `RESULTS.md` — all form answers with measured numbers
- `task3_draft.md` — Task 3 evaluation-task proposal
