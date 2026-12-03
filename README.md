# ML Speedruns

**Five ML builds started in one day, from scratch: classic ML → CNN → tool-using agent → BERT fine-tune → LLM SFT.**

![date](https://img.shields.io/badge/speedrun%20date-2026--12--02-blueviolet)
![python](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)
![pytorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![huggingface](https://img.shields.io/badge/Transformers%20%7C%20PEFT%20%7C%20TRL-FFD21E)
![langgraph](https://img.shields.io/badge/LangGraph-1C3C3C?logo=langchain&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)

Each notebook is one timed run. I wrote it from a blank file with no templates and stopped when time ran out. The notebooks are committed exactly as they ended, outputs included.

## Recordings

| Date | Recording | Notes |
|---|---|---|
| 2026-12-02 | [▶ Watch on YouTube](https://www.youtube.com/watch?v=-OHUUIRpC50&t=2762s) | OBS froze partway through the session and the later, faster times were lost. This is the last recording before the freeze. |

---

## Timeline

| Date | # | Speedrun | Task | Stack | Hardware | Headline result |
|---|---|---|---|---|---|---|
| 2026-12-02 | 1 | [Classic ML](december-02-2026/classic-ml-speedrun.ipynb) | House-price regression | pandas, seaborn, scikit-learn | Local | EDA + correlation analysis on 10k homes |
| 2026-12-02 | 2 | [MNIST CNN](december-02-2026/MNIST-speedrun.ipynb) | Digit classification | PyTorch, torchvision | Local GPU | 2-block Conv/BatchNorm CNN |
| 2026-12-02 | 3 | [Web-search agent](december-02-2026/agent-speedrun.ipynb) | Tool-calling ReAct-style agent | LangGraph, LangChain, GPT-4o, DuckDuckGo | Local | Answers live news queries end to end |
| 2026-12-02 | 4 | [BERT sentiment](december-02-2026/bert-speedrun.ipynb) | IMDB binary sentiment | PyTorch, Transformers | Colab G4 | **93.46 % acc · 0.934 F1** |
| 2026-12-02 | 5 | [Llama-3.2-1B SFT](december-02-2026/llama-3-2-1B-sft-speedrun.ipynb) | Instruction tuning on Alpaca | Transformers, PEFT (QLoRA), bitsandbytes | Colab G4 | Train loss **1.36 → 1.33** with only **0.069 %** of params trained |

> Notebooks live in a folder named for the day they were run (`december-02-2026/`). The order follows when each notebook was written and last saved on 2026-12-02. The notebooks store no exact start or end times.


## Rules

1. **All Code HAS to be recorded on OBS with a timer**: You have to record and time every second of your run or else it never happened.
2. **You can hide screen for personal information like api keys or secret access stuff**: You may freeze your screen to conceal personal infromation, but you cannot write code during that time.
3. **All datasets are done when inference or metrics have been recorded**
4. **You cannot repeat dataset's with the same exact tasks**: If you speed run MNIST for image classification, you must do a different task if you use the same dataset.
5. **You can use notebooks**
6. **You must post your recording when done or notebooks with documented times**
7. **You Cannot post something different compared to what was in your run**: You cannot go back and edit your notebook from your speed run to make it look `nice`. If you git commit the run and the notebook was left with no output cells, that is ok, you can run them. You cannot change source code.


---

## Results highlights

### BERT on IMDB (25k train / 25k test)

| Epoch | Train loss | Train acc | Val loss | Val acc | Val F1 |
|---|---|---|---|---|---|
| 1 | 0.2358 | 0.9057 | 0.1939 | 0.9329 | 0.9312 |
| 2 | 0.1192 | 0.9578 | **0.1665** | 0.9343 | **0.9358** |
| 3 | 0.0633 | 0.9796 | 0.2092 | 0.9325 | 0.9311 |
| 4 | 0.0424 | 0.9861 | 0.1950 | **0.9346** | 0.9340 |

Validation loss is lowest after epoch 2. Train accuracy keeps rising while validation stays flat, so the model starts to overfit after that point.

### Llama-3.2-1B QLoRA SFT on `yahma/alpaca-cleaned`

- **Trainable params:** 851,968 of 1,236,666,368 (**0.0689 %**)
- **Data:** 46,584 train / 5,176 held-out examples, max length 128
- **Training:** 2 epochs × 11,646 steps, about 11.5 min per epoch on a Colab G4
- **Avg train loss:** epoch 1 **1.3596**, epoch 2 **1.3298**

Sample generation from the held-out set:

```text
### Instruction: Rearrange the following sentence to make the sentence more interesting.
### Input:       She left the party early

Reference: Early, she left the party.
Model:     She left the party early, but she didn't want to disappoint her friends.
```

---

## The runs

### 2026-12-02 — #1 Classic ML: house-price regression
[`december-02-2026/classic-ml-speedrun.ipynb`](december-02-2026/classic-ml-speedrun.ipynb) · data: [`dataset.csv`](dataset.csv), 10,000 homes with 11 features (year, age, beds, baths, home/parcel size, pool, distance to CBD and lakes, coordinates)

- **Built:** an EDA pass covering nulls, cardinality, dtypes, `describe()` and a correlation heatmap. Imports for a model bake-off are in place: Linear, Ridge, Lasso, Decision Tree, Random Forest, Gradient Boosting and KNN regressors.

### 2026-12-02 — #2 MNIST CNN
[`december-02-2026/MNIST-speedrun.ipynb`](december-02-2026/MNIST-speedrun.ipynb)

- **Built:** data loaders and a 2-block CNN (Conv 3×3 → BatchNorm → ReLU → MaxPool, at 32 and 64 channels), followed by FC 3136 → 512 → 10. Uses Adam (lr 1e-3) and cross-entropy.

### 2026-12-02 — #3 Web-search agent
[`december-02-2026/agent-speedrun.ipynb`](december-02-2026/agent-speedrun.ipynb)

- **Built:** a LangGraph `StateGraph` with an `agent` node (GPT-4o, temperature 0, with tools bound) and a `ToolNode` that wraps DuckDuckGo search. A router sends the flow to `tools` while the model keeps making tool calls and ends once it answers directly.
- **Result:** given "What is going on in the news today?", it searches, then returns a cited summary of the day's headlines.

### 2026-12-02 — #4 BERT sentiment classifier
[`december-02-2026/bert-speedrun.ipynb`](december-02-2026/bert-speedrun.ipynb)

- **Built:** a custom `Dataset` and tokenization pipeline, and `bert-base-uncased` with a linear head on the pooled output. Hand-written train and eval loops (AdamW, lr 2e-5, 4 epochs) report accuracy and F1.
- **Result:** **93.46 % accuracy and 0.934 F1** on the IMDB test split. See the table above.

### 2026-12-02 — #5 Llama-3.2-1B supervised fine-tuning
[`december-02-2026/llama-3-2-1B-sft-speedrun.ipynb`](december-02-2026/llama-3-2-1B-sft-speedrun.ipynb)

- **Built:** a 4-bit NF4 quantized Llama-3.2-1B with a LoRA adapter (r = 8, α = 8). A custom SFT `Dataset` uses the Alpaca prompt template and sets the prompt tokens' labels to `-100`, so loss is computed on response tokens only. The training loop is hand-written, with gradient clipping and a cosine LR schedule.
- **Result:** loss went down over 2 epochs, and the model learned to answer in the instruction/response format. Sample outputs are in the notebook.
- **Next:** `out_proj` doesn't exist in Llama, so the adapter only lands on `q_proj` and `v_proj`. Targeting `o_proj` and the MLP layers is the obvious next step.

---

## Reproduce

```bash
python -m venv venv && source venv/bin/activate
pip install torch torchvision transformers datasets peft trl bitsandbytes \
            scikit-learn pandas seaborn langchain-openai langchain-community langgraph ddgs python-dotenv jupyter
```

- **Agent:** create a `.env` file containing `OPENAI_API_KEY=...`. It is git-ignored.
- **BERT / Llama:** these ran on Google Colab with a G4 GPU. Llama-3.2 is a gated model, so accept the license on Hugging Face and log in with `huggingface_hub.login()`.
- **MNIST:** the dataset downloads to `./MNIST` on first run.

## Layout

```
.
├── december-02-2026/                   # one folder per speedrun day
│   ├── classic-ml-speedrun.ipynb       # 1 · regression EDA
│   ├── MNIST-speedrun.ipynb            # 2 · CNN
│   ├── agent-speedrun.ipynb            # 3 · LangGraph search agent
│   ├── bert-speedrun.ipynb             # 4 · BERT IMDB sentiment
│   └── llama-3-2-1B-sft-speedrun.ipynb # 5 · Llama-3.2-1B QLoRA SFT
├── dataset.csv                         # housing data for run 1
├── LICENSE                             # MIT
└── MNIST/raw/                          # MNIST data for run 2 (downloaded, git-ignored)
```

The times will be better. And that was sub 3 hours.



### Do not worry about it being Perfect.

Speed runs are not perfect, you try and do a task as fast as humanly possible.

## License

The code in this repo is released under the [MIT License](LICENSE).

Datasets and model weights keep their own licenses: MNIST, IMDB (`stanfordnlp/imdb`), Alpaca-cleaned (`yahma/alpaca-cleaned`, CC BY-NC 4.0), and Llama 3.2 (Llama 3.2 Community License).
