# v5: merge of your Drive results, API-free OCR, and the model list

## 1. How your finished work is merged into the website
Your Drive already holds: ASR transcripts for L1-L17 (`all_transcripts.csv`, 250 chunks), keyframes for L1-L17
(`Predictions_Clean/L*/cleanNN.png` + `predictions_all.csv`), and Gemini OCR + Qwen3 output for **L1 only**.

```
python tools/merge_colab_results.py ^
   --transcripts all_transcripts.csv --predictions predictions_all.csv --frames Predictions_Clean ^
   --ocr L1_gemini_ocr_v2.csv --out bundles
python tools/merge_colab_results.py ... --out bundles --upload --base http://127.0.0.1:8000 ^
   --email <you> --password <pw> --videos <folder with L1.mp4 ... L17.mp4>
```
Each lecture becomes a bundle (transcript chunks, slides at the right timestamp, OCR text where it exists).
After import, open the lecture and press **Process**: the website runs OCR on the slides that still have none,
re-aligns audio + slides, and writes the E1/E2/E3 summaries. Nothing is re-transcribed.

## 2. OCR without an API
| Option | What it is | Use when |
|---|---|---|
| `tesseract` (ben+eng) | classic open engine, runs on the PC, preprocessing included | quick baseline, printed slides |
| `WORKER_OCR=qwen_vl` | **Qwen2.5-VL-3B** (open weights) on the Colab GPU worker, 4-bit | **recommended**: Bangla+English+formulas in reading order |
| `WORKER_OCR=easyocr` | small trained OCR model, Bangla+English | fallback, no big download |
| qwen_vl + `WORKER_OCR_ADAPTER` | Qwen2.5-VL **plus your own LoRA adapter** | the "trained model" option |

Training recipe for the adapter (honest scope): take 60-150 keyframes from L1-L17, let the base model draft the text,
correct it by hand (your Gemini L1 output can be a starting draft), then LoRA fine-tune (r=16, q/k/v/o, 3 epochs, lr 1e-4)
on corrected pairs, keeping some lectures out as a test set. Report CER on the held-out slides. Handwritten board text
will stay the weakest case; say so in the thesis.

## 3. What was added to the website that was not there before
Pipeline and data
1. Upload -> audio extraction -> 15 s chunks -> ASR -> keyframes -> OCR -> alignment -> summaries as one background job with live progress, cancel, and recovery after restart.
2. Pluggable ASR (faster-whisper, HF transformers, GPU worker), OCR (Tesseract, Qwen2.5-VL, EasyOCR, remote, optional API) and summariser backends from `.env`.
3. Keyframe extraction with board reconstruction and teacher masking; slide-swap detection.
4. Experiment configs E1 audio only, E2 audio+OCR, E3 full multimodal, kept side by side per lecture.
5. Timestamp alignment of transcript chunks, slides and visual cues into one timeline.
6. Incremental window summaries (the "running" summary) and a final evidence-cited summary with a verifier.
7. Colab GPU worker (ASR, OCR, LLM) reached over a tunnel; the site itself stays on a normal laptop.
8. Live lecture mode: browser audio/frames streamed in, running summary during the lecture.
Student and teacher features
9. "What did I miss?" catch-up for any time range.
10. Studio page: transcript, slides, summaries, chapters, flashcards, key and exam points with citations.
11. Export of summaries to PDF/DOCX/Markdown/JSON.
12. Teacher-only reference transcripts/summaries and an evaluation page (WER, CER, ROUGE, BERTScore, latency/RTF) with CSV.
13. Admin job monitor with logs.
Added in v5
14. `tools/merge_colab_results.py`: one command merges all Drive results into website lectures.
15. ASR glossary correction (`data/glossary.json`, Bangla phonetic skeleton + Latin fuzzy match + confusion map) applied to every new transcript.
16. OCR boilerplate cleanup (logos/watermarks repeated on most frames).
17. Deterministic exam-star extraction ("MCQ three star") added to every final summary with its evidence chunk; the LLM never guesses it.
18. Worker default ASR changed to the HF baseline `kayees/whisper-medium-bn-en-cs` because the CT2 conversion scored 65% WER.
19. New OCR engines on the worker (Qwen2.5-VL with optional LoRA adapter, EasyOCR).

## 4. Summarisation models and how each is used
| Model / method | Where it runs | Role |
|---|---|---|
| Extractive TF-IDF centrality (built in) | the website, no GPU | default fallback; also builds structure (chapters, keywords, flashcards) for hybrid output |
| **Qwen3-4B-Instruct-2507**, 4-bit NF4 | Colab (your notebook) or GPU worker `/generate` | main abstractive summariser; strict evidence-only JSON prompt, chunk citations, long lectures summarised in parts then merged |
| Seq2seq model (BanglaT5-style, via `SUMMARY_HF_MODEL`) | worker or `hf_local` | optional encoder-decoder path; same JSON/hybrid handling |
| OpenAI-compatible / Gemini | only if you put a key in `.env` | optional, off by default (you chose no APIs) |
| Notebook techniques ported | website | glossary correction, OCR cleanup, star extraction, claim verification (`verify_claims`, `quote_support`), term protection (`protect_terms`) |
Verification: every cited chunk is checked against the transcript (and slide text for E2/E3) on the server; unsupported points are flagged for a human.
Qwen3 so far was run on L1 only (three prompt versions, v3 best). Running it on L2-L17 is the next step.

## 5. Still to do on your side
- Run Qwen3 summarisation for the other lectures (worker `/generate`) and write human reference summaries for ROUGE/BERTScore.
- Add your own course terms to `data/glossary.json`.
- Optional: the OCR LoRA adapter above.
