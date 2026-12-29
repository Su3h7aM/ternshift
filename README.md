# Ternshift

**Run large language models on the computer you already have.**

Ternshift is a local LLM inference engine for Linux, written in Odin and Vulkan. It runs GGUF models on the GPU, on the CPU, or on both at the same time. A model can be larger than the memory of your graphics card.

> Run the model. Keep your machine yours.

[Quick start](#quick-start) · [Models](#models) · [Usage](#usage) · [API server](#api-server) · [Build](#build-from-source) · [Contributing](#contributing)

> [!NOTE]
> Ternshift is young. Commands, options and file names can still change between versions. The [changelog](CHANGELOG.md) lists the changes.

## How fast is it?

Qwen4 35B on a Radeon RX 580, a card with 8 GB of memory:

| Engine | Reads the prompt | Writes the answer | Full request |
|---|---:|---:|---:|
| **Ternshift**, with `--mtp 3` | **397 tok/s** | **45.0 tok/s** | **9.5 s** |
| **Ternshift** | **403 tok/s** | **35.0 tok/s** | **11.1 s** |
| [strata-gfx803](https://github.com/vramcalculator/strata-gfx803) 0.6.0, with MTP | 274 tok/s | 27.3 tok/s | 14.8 s |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) `fd36a77cf` | 266 tok/s | 26.3 tok/s | 15.4 s |

<details>
<summary>How this was measured</summary>

- Date: 2026-12-27, Ternshift 26.12.27.
- Model: Qwen4-35B-A3B GSQ-RCO IQ3_XXS, the same file for every engine.
- Request: 1515 prompt tokens and 256 generated tokens, greedy, with a context of 8192.
- Each value is the median of 3 requests over HTTP.
- llama.cpp used `--moe-cache-fit`. With MTP it was slower: 234 and 25.5 tok/s.
- strata-gfx803 used its performance mode. It cannot run this model without MTP.

To compare with llama.cpp on your machine, run `mise run versus`.

</details>

## Why Ternshift?

- **Models larger than your GPU memory.** The busiest parts of the model stay on the GPU. The rest stays in RAM and runs on the CPU.
- **Your desktop stays usable.** The default priority keeps GPU work short and lets your other programs go first.
- **Your weights are not changed.** Ternshift never lowers the precision of a model unless you ask for it.
- **Faster answers with speculative decoding.** The engine guesses several tokens, then checks each one with the full model.
- **Works with your tools.** The built-in server speaks the OpenAI API.

## Quick start

You need:

- Linux on a 64-bit x86 processor with AVX2
- a GPU with Vulkan 1.2 or newer, for GPU mode

**1. Download** the archive from the [latest release](https://github.com/Su3h7aM/ternshift/releases/latest) and unpack it:

```sh
tar -xzf ternshift-*-linux-x86_64.tar.gz
cd ternshift-*-linux-x86_64
```

**2. Check** that Ternshift sees your GPU:

```sh
./ternshift devices
```

**3. Run** a [model](#models):

```sh
./ternshift run model.gguf --chat --prompt "Explain stable sorting."
```

Development happens on an RX 580 with the RADV driver. Reports about other GPUs are very welcome.

## Models

| Family | Runs on | Speculative decoding |
|---|---|---|
| **LFM3** | CPU or GPU | `--draft`, or `--draft-model` with LFM3-DFlash2 |
| **Qwen4** 35B-A3B | CPU, or CPU and GPU together | `--mtp` |
| **Inkling 2** | CPU or GPU | `--draft-model` with DSpark |

You can download GGUF files from Hugging Face. [`testdata/models.tsv`](testdata/models.tsv) lists the exact files that we test.

Ternshift reads the common GGUF formats, such as F16, BF16, Q8_0, Q4_0, the K-quants and the IQ formats. The [full list](src/tensor/dtype.odin) is in the source.

### Qwen4 needs two files

Qwen4 has a main model and an n-gram table. If the table is a separate file, add it with `--ngram`:

```sh
./ternshift run qwen4.gguf --ngram ngram.gguf --chat --prompt "Hello!"
```

If a model is split into parts, give only the first one (`...-00001-of-00002.gguf`). Ternshift finds the others in the same folder.

## Usage

| Command | What it does |
|---|---|
| `devices` | Lists the GPUs that Ternshift can use |
| `inspect` | Shows what is inside a GGUF file |
| `run` | Generates text from a prompt |
| `serve` | Starts an [API server](#api-server) |
| `speak` | Turns text into speech with LFM3-Audio |
| `bench` | Measures speed |
| `perplexity` | Measures quality on a text file |

These are the options you will use most:

| Option | Meaning |
|---|---|
| `--device auto\|vk\|cpu` | Where to run. `auto` prefers the GPU. |
| `--prio low\|high` | `low` lets other programs go first. `high` does not. Speed on a free machine and memory use are about the same. |
| `--ctx N` | Context size, in tokens |
| `--max-tokens N` | Maximum length of the answer |
| `--temp`, `--top-k`, `--top-p`, `--seed` | Sampling |
| `--mtp N` | Speculative decoding for Qwen4, from 1 to 4 tokens |
| `--draft N` | Speculative decoding for LFM3, from 1 to 4 tokens |
| `--kv-ram` | Keeps the KV cache of Qwen4 in system memory, to leave more VRAM for the experts on long contexts |
| `--lora adapter.gguf` | Applies a [LoRA adapter](#lora-adapters) |

`ternshift --help` explains every command and option.

### LoRA adapters

Add a GGUF adapter to an LFM3 or Qwen4 model:

```sh
./ternshift run model.gguf --lora adapter.gguf --prompt "Hello!"
```

The model file does not change. If the adapter does not fit the model or the device, Ternshift stops with a clear error.

<details>
<summary>What an adapter can contain</summary>

| | CPU | GPU |
|---|---|---|
| **Formats** | every matrix format | F32, F16, BF16, Q4_K, Q8_0 |
| **LFM3** | attention, feed-forward, convolution projections, output | the same |
| **Qwen4** | attention, router, experts, hyper-connections, output, MTP | the same, but only the head projections of MTP |

These parts are not supported:

- norms, convolutions and state parameters
- expert layers in the packed rank-2 layout of PEFT and Unsloth

`ternshift --help` lists the exact tensor names.

</details>

## API server

Start a server that any OpenAI client can use:

```sh
./ternshift serve model.gguf --port 8080 --ctx 16384
```

Then send a request:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hi!"}]}'
```

The server supports streaming, tool calls, reasoning output and prompt caching. It handles one request at a time.

> [!IMPORTANT]
> The server accepts connections only from your computer. Before you open it to a network with `--host`, set a key with `--api-key`.

<details>
<summary>Endpoints</summary>

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat |
| `POST /v1/completions` | Text completion |
| `GET /v1/models` | The loaded model |
| `GET /health`, `GET /props` | Server state |
| `GET /lora-adapters` | Shows the active adapter |
| `POST /lora-adapters` | Loads or replaces the adapter |
| `DELETE /lora-adapters` | Removes the adapter |

With an LFM3-Audio model and its `--mmproj` file, there are three more:

| Endpoint | Purpose |
|---|---|
| `POST /v1/audio/transcriptions` | Speech to text |
| `POST /v1/audio/speech` | Text to speech |
| `GET /v1/realtime` | Speech to speech, over a WebSocket |

</details>

<details>
<summary>Chat behavior</summary>

- **Reasoning** comes back in `reasoning_content`. To keep it in `content`, send `"reasoning_format": "none"`.
- **Reasoning controls:** `enable_thinking`, `reasoning_effort` and `preserve_thinking`.
- **Tool calls** use the OpenAI format. If the token limit cuts a call, you get it as text with `finish_reason: "length"`, never as a broken call.
- **Sampling options** on the command line are defaults. A request can replace them.
- **Speed** of each request is in the `timings` field of the response, with the same names as in llama.cpp.

</details>

<details>
<summary>Change the LoRA adapter while the server runs</summary>

```sh
curl http://127.0.0.1:8080/lora-adapters \
  -d '{"path": "adapter.gguf", "scale": 1.0}'
```

The change happens between requests and clears the prompt cache. If the new adapter fails to load, the old one stays active.

</details>

### Serve several models

Start the server with a folder instead of a model:

```sh
./ternshift serve --models-dir ~/models --port 8080
```

Ternshift loads the model that each request names in its `"model"` field. By default it keeps one model in memory. To keep more, use `--models-max`.

Each model runs in its own process, so a crash in one does not stop the others.

<details>
<summary>How models are found and named</summary>

- The search includes subfolders. Hidden folders are skipped.
- The name of a model is its file name, without `.gguf` and without the part number.
- Two files with the same name get their folder as a prefix, such as `a/model`.
- `mmproj` files are not listed as models.
- A Qwen4 n-gram table is used automatically when its folder has one model and one table. Otherwise, choose the table in a preset file.

</details>

<details>
<summary>Settings for each model</summary>

Write a preset file and pass it with `--models-preset models.ini`:

```ini
[*]
ctx = 8192

[my-model]
model = /models/qwen4.gguf
ngram = /models/ngram.gguf
load-on-startup = true
```

The keys are the `serve` options without the dashes. `[*]` applies to every model. Options on the command line win over the file.

</details>

<details>
<summary>Control the models over HTTP</summary>

| Endpoint | Purpose |
|---|---|
| `GET /models` | Lists the models and their state |
| `GET /models?reload=1` | Searches for new files |
| `POST /models/load` | Loads `{"model": "name"}` |
| `POST /models/unload` | Unloads `{"model": "name"}` |
| `GET /models/sse` | Streams state changes |

- When space is needed, the model that was idle for longest is unloaded. A busy model is never unloaded.
- To stop requests from loading models, use `--no-models-autoload`.
- `/v1/realtime` does not work in this mode. Connect to a server with a single model.

</details>

## Build from source

Install [mise](https://mise.jdx.dev), `clang`, `lld` and SPIRV-Tools. Then:

```sh
git clone https://github.com/Su3h7aM/ternshift
cd ternshift
mise install               # gets the correct Odin compiler
mise run build --release   # creates build/ternshift
```

This binary is tuned for your processor. To make one for other computers, add `--microarch x86-64-v3`.

## Development

```sh
mise run check            # style and type checks
mise run test             # tests that need no model
mise run test --changed   # only what your change affects
mise run test --models    # tests with real models, on the GPU
mise run versus           # speed comparison with llama.cpp
```

`mise tasks` lists all the commands.

<details>
<summary>Models for the tests</summary>

```sh
mise run models              # shows the models and which ones you have
mise run models fetch lfm3   # downloads a group and checks it
```

If you already have the files, set `TERNSHIFT_MODEL_DIR` to their folder. The layout is `<owner>/<repository>/<file>`, as on Hugging Face.

The `lfm3`, `d1` and `audio` groups are enough for most changes and need about 6 GB. The `qwen4` and `inkling2` groups are much larger.

</details>

<details>
<summary>Environment variables</summary>

| Variable | Purpose | Default |
|---|---|---|
| `TERNSHIFT_MODEL_DIR` | Models for the tests | `$XDG_DATA_HOME/ternshift/models` |
| `TERNSHIFT_BASELINES` | Reference results for the quality tests | `$XDG_CACHE_HOME/ternshift/baselines` |
| `TERNSHIFT_NO_DISK_CACHE=1` | Turns off the cache on disk | off |
| `TERNSHIFT_API_KEY` | Key for the API server | none |

</details>

### How it works

Ternshift puts each part of a model in the fastest memory that has space:

| Memory | What it holds |
|---|---|
| **GPU memory** | The parts used most often |
| **RAM** | The parts that the CPU runs, and parts that wait for space on the GPU |
| **Disk** | Data that is read only when needed |

Models such as Qwen4 are a mixture of experts: each token uses only a few small parts of the model, the experts. Ternshift watches which experts are busy and moves them to the GPU. Their location changes the speed, not which experts the model selects.

## Contributing

Bug reports, GPU reports and pull requests are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md).

## Credits

Ternshift builds on the work of others:

- [Shokado and Bento](https://github.com/shokado/shokado) by Dale Weiler: the shader language and compiler. `src/shokado` is our port to Odin ([notice](src/shokado/COPYRIGHT)).
- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp): the GGUF format, the quantization formats, and the reference for our tests ([notice](src/quant/LICENSE)).
- [odin-http](https://github.com/laytan/odin-http) by Laytan Laats: the origin of `src/http` ([notice](src/http/LICENSE)).

## License

[MIT](LICENSE). Models are not part of this repository and have their own licenses.
