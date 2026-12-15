# Reproduce the release files

These steps make the BF16 checkpoint and the IQ4_XS GGUF from the original model. They need a CPU machine with about 32 GB of RAM and about 260 GB of free disk. No GPU is needed.

## Inputs

| Input | Source |
|---|---|
| Original model | `ukisai/Swift-Qwen4-35B-A3B` at revision `b4be5d497ee6c2ac6312aa32f88fdfead364422e` |
| Edit plan | `artifacts/v012-plan.json`: for layers 10 to 39, one unit direction (2,048 values) and the weights `attn = shexp = exps = 1` |
| llama.cpp | release b13269 (source for the converter, binaries for `llama-quantize`) |
| Importance matrix | `mradermacher/Swift-Qwen4-35B-A3B-i1-GGUF`, file `Swift-Qwen4-35B-A3B.imatrix.gguf`, revision `ecc3a3b4` |
| Type list | `artifacts/official_types.txt`: the tensor types of the official `ukisai/Swift-Qwen4-35B-A3B-GGUF` IQ4_XS file (revision `660ec6cb`), one `^name$=type` line per tensor |

## BF16 checkpoint

```sh
python3 src/swift4_abliteration/export_bf16.py artifacts/v012-plan.json ORIGINAL_DIR OUT_DIR
```

For each writer tensor `W` (attention output, shared-expert down projection, routed-expert down projections) in layers 10 to 39, the script computes `W' = W − r rᵀ W` in float64 and stores the result in BF16. It copies all other files and tensors unchanged. At the end it prints a writer digest (SHA-256 over the 120 writer tensors in a fixed order). The expected value is `e1b7e9d361e9b7c5fcbda5351ed4440fda4de7df4d473dd538c8b0e7def4f1dc`.

## IQ4_XS GGUF

```sh
python scripts/gguf_convert.py LLAMA_CPP_SRC artifacts/v012-plan.json ORIGINAL_DIR v012-bf16.gguf
llama-quantize --imatrix Swift-Qwen4-35B-A3B.imatrix.gguf --exclude-weights ple_conv1d \
  --tensor-type-file artifacts/official_types.txt v012-bf16.gguf Swift-Qwen4-35B-A3B-Abliterated-IQ4_XS.gguf IQ4_XS
```

`gguf_convert.py` runs the llama.cpp converter on the original checkpoint and applies the same edit to each writer tensor while the converter reads it. It prints the same writer digest as above. The BF16 GGUF is about 113 GB (it can be deleted after quantization). The converter needs `transformers` 5 and `tiktoken` for the tokenizer. The importance matrix has one entry (`blk.1.ple_conv1d`) with an old shape. That tensor is stored as F16, so it is quantized without the matrix.

Expected result: 32,036,540,544 bytes, SHA-256 `674981d0147b60277b738143ee4ab6c15d4e9ba8b36788b4b89c831291855491` (with llama.cpp b13269 and 4 threads).
