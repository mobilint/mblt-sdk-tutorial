# Large Language Model (LLM) Compilation

This tutorial compiles [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) with Mobilint `qbcompiler` and prepares it for runtime inference.

## Prerequisites

- `qbcompiler`
- A Hugging Face account with access to the Llama model
- Optional CUDA GPU

```bash
pip install -r requirements.txt
huggingface-cli login --token <your_huggingface_token>
```

## 1. Generate Calibration Data

Calibration uses Wikipedia text from all eight languages officially supported by Llama 3.2: English, German, French, Italian, Portuguese, Hindi, Spanish, and Thai.
The default 128 samples are distributed evenly across those languages.
`--languages` changes the calibration language list and does not restrict the runtime language.
Korean input is possible but is not officially supported by the model.

```bash
python generate_calib.py \
  --model-id meta-llama/Llama-3.2-1B-Instruct \
  --output-dir ./calibration_data
```

## 2. Compile W8

`compile_model.py` generates an MBLT and then compiles that MBLT into an MXQ.

```bash
python compile_model.py \
  --model-path meta-llama/Llama-3.2-1B-Instruct \
  --mblt-path ./Llama-3.2-1B-Instruct.mblt \
  --calib-data-path ./calibration_data/datas/meta-llama-Llama-3.2-1B-Instruct/multilingual \
  --save-path ./Llama-3.2-1B-Instruct-W8.mxq \
  --target-device aries-rb
```

### Supported Devices

| Device | Support |
| --- | --- |
| `aries-rb` | Supported |
| `regulus-rb` | Supported |
| `regulus-ra` | Not supported |

## Optional: Compile W4V8

```bash
python compile_model_4bit.py \
  --model-path meta-llama/Llama-3.2-1B-Instruct \
  --mblt-path ./Llama-3.2-1B-Instruct.mblt \
  --calib-data-path ./calibration_data/datas/meta-llama-Llama-3.2-1B-Instruct/multilingual \
  --save-path ./Llama-3.2-1B-Instruct-W4V8.mxq \
  --target-device aries-rb
```

## 3. Prepare the Runtime Model

Both W8 and W4V8 use the configuration files, tokenizer, and embeddings from the `main` branch of `mobilint/Llama-3.2-1B-Instruct-aries-rb`.
`prepare_model.py` copies the local MXQ specified by `--mxq-path` to the output folder and sets `mxq_path` in `config.json` to the file name.

For W8, run:

```bash
python prepare_model.py \
  --mxq-path ./Llama-3.2-1B-Instruct-W8.mxq \
  --output-folder ./llama-mxq-w8
```

For W4V8, run:

```bash
python prepare_model.py \
  --mxq-path ./Llama-3.2-1B-Instruct-W4V8.mxq \
  --output-folder ./llama-mxq-w4v8
```

Continue with the [LLM runtime tutorial](../../runtime/python/llm/README.md).
