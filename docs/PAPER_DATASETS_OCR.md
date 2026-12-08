# EACL 2026 paper, datasets and OCR choice

## The paper (Findings of EACL 2026, pp. 6624-6643)
"Abstractive Summarization of Bengali Academic Videos Based on Audio Subtitles" (Deya, Shama, Aziz, Reza, Salim).
- ASR: Google speech service on **45 s audio chunks** with level boost; WER 0.2825 with pre-processing, 0.3672 without.
- Overlap in the paper is on the **text** side: sentence-aware chunks (max 512 tokens) with **one sentence overlap**.
  The audio chunks are not overlapped. No OCR or slides.
- Summaries: fine-tuned BanglaT5 (ROUGE-1 0.40), titles: mT5-XLSum fine-tune.
- Data/code: https://github.com/LamisaDeya/Bangla-Video-Summarization
  (`titles_dataset.xlsx` works; `Summarization_dataset.xlsx` in the repo is a 2-byte placeholder, so ask the authors
  for the real 10,029-pair file).

## What this project does (15 s chunks + overlap)
- Chunks stay **15 s** on the timeline. Each chunk is transcribed with `PIPELINE_CHUNK_OVERLAP_SEC` (default 3 s)
  of extra audio on both sides, so words on a cut are not lost.
- `improve.merge_overlap` removes the words the previous chunk already ended with, so the transcript has no repeats.
- Window summaries use the chunks as before (the paper's 1-sentence text overlap can be added in the summary prompt).

## Datasets for this thesis
| Need | Dataset | Notes |
|---|---|---|
| Bangla lecture summaries | Deya et al. repo above | 213 videos, 10,029 pairs (ask authors for the xlsx) |
| Bangla ASR fine-tuning | Common Voice Bengali, OpenSLR 53 (229 h), OOD-Speech (2000 h), Shrutilipi (443 h) | CC licences; domain is not lectures |
| Domain ASR | your 17 lectures (`drive_data`) + glossary | the only Banglish lecture audio you have |
| Slides / board OCR | your own frames (`Predictions_Clean`) with hand-checked text | no public Banglish whiteboard set found |

## OCR: which engine
Published comparisons (Qwen2.5-VL technical report; a Gemini vs Qwen vs Tesseract test) put vision-language models far ahead of
EasyOCR/Tesseract on handwriting. Your own EasyOCR output on the whiteboard confirms it.
- **Now (no GPU): `OCR_BACKEND=gemini`**, models `gemini-3.5-flash` then fallbacks (set in `OCR_GEMINI_MODEL`).
- **With GPU later: Qwen2.5-VL (`WORKER_OCR=qwen_vl`)**, optionally with your LoRA adapter.
- Not recommended: EasyOCR / Tesseract for handwritten boards.
I could not run these engines on your frames from here; check on 5 of your own frames with the "read the slides again"
option before relying on it.

## Local Corpus Layout
- `drive_data/all_transcripts.csv` — collected Bangla/Banglish lecture transcripts across L1–L17.
- `drive_data/L1_gemini_ocr_v2.csv` and `drive_data/predictions_all.csv` — OCR and summary prediction outputs.
- `drive_data/Predictions_Clean/` — hand-curated clean keyframes (`L1`–`L17`) and per-lecture prediction CSVs.
