# Model training and integration notes

## What the Colab notebook (lecture_pipeline_v5.ipynb) shows was used

| Part | What | Trained by us? |
|---|---|---|
| ASR model | `kayees/whisper-medium-bn-en-cs-faster` — Whisper medium, Bangla-English code-switching, CTranslate2 build for faster-whisper | fine-tuned (base: Whisper medium) |
| ASR decoding | language `bn`, beam 1, no VAD, no prompt; 16 kHz mono, 15 s chunks | — |
| Fine-tuning data | `finetuning_dataset/reference_kayees_audio_paths_repaired.csv` (audio chunk ↔ text) | — |
| Reference transcripts | `transcripts/reference/reference_transcripts_reviewed.xlsx` (ElevenLabs output, reviewed by hand), `reference_transcripts_with_kayees.xlsx` | — |
| Test split | lectures L1 and L8 | — |
| ASR metrics | jiwer WER / CER | — |
| Teacher mask | YOLOv8s-seg (COCO, person class) | no, pretrained |
| OCR | Gemini 2.5 Flash | no, API |
| Summariser | Qwen3-4B-Instruct-2507, 4-bit NF4 (bitsandbytes), prompted | no |
| Environment | Colab T4, PyTorch, transformers, accelerate, bitsandbytes, faster-whisper, ultralytics, pandas, openpyxl | — |

The training script itself is not in the files received; fill in: base checkpoint, number of hours/chunks,
epochs, learning rate, batch size, and the CTranslate2 conversion command.

## Using your own trained ASR model in the website (no API)

1. Convert the transformers checkpoint to CTranslate2:
   `ct2-transformers-converter --model <checkpoint folder> --output_dir whisper-bn-ct2 --quantization int8_float16 --copy_files tokenizer.json preprocessor_config.json`
2. Either copy the folder to the PC and set `ASR_BACKEND=faster_whisper`, `ASR_MODEL=E:\models\whisper-bn-ct2`,
   or keep it on Drive and serve it from the GPU worker notebook (`gpu_worker/LectureLens_GPU_Worker_Colab.ipynb` or `gpu_worker/LectureLens_GPU_Worker_Kaggle.ipynb`) with `ASR_BACKEND=remote`.
   A transformers checkpoint also works directly: `ASR_BACKEND=hf_transformers`, `ASR_MODEL=<folder>`.
