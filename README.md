# NanoWakeWord Trainer

A [UV](https://docs.astral.sh/uv/)-based CLI for training custom wake word models with [NanoWakeWord](https://github.com/arcosoph/nanowakeword).

This project adapts the [official Colab training notebook](https://github.com/arcosoph/nanowakeword) into a reproducible, local Python project — no Colab required, no dependency headaches.

## Prerequisites

- **Python 3.13+**
- **[UV](https://docs.astral.sh/uv/)** package manager
- **PortAudio** (only needed for live microphone testing):
  ```bash
  # Ubuntu/Debian
  sudo apt install portaudio19-dev
  # macOS
  brew install portaudio
  ```

## Quick Start

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/nanowakeword-trainer.git
cd nanowakeword-trainer

# 1. Download training datasets (RIR + background noise)
uv run python main.py prepare-data

# 2. Edit default_config.yaml with your wake word and settings
#    (see Configuration section below)

# 3. Generate the full training config
uv run python main.py create-config

# 4. Train the model
uv run python main.py train

# Or run everything in one shot:
uv run python main.py all
```

UV handles all dependency installation automatically on first run.

## Configuration

Edit [`default_config.yaml`](default_config.yaml) to customize your model. Key settings:

```yaml
target_phrase: "Hey TARS"      # Your wake word
model_name: "hey_tars_v1"     # Output model name

steps: 20000                   # Training steps
positive_samples: 2500         # Number of positive TTS samples
num_workers: 8                 # DataLoader workers

custom_negatives:              # Hard negative phrases (sound-alikes)
  - "hey stars"
  - "hey cars"
  - "hey there"
```

After the first run, set `generate_clips: false` and `transform_clips: false` in the config to skip regeneration on subsequent training runs.

See the file for all available options with inline documentation.

## Commands

| Command | Description |
|---------|-------------|
| `uv run python main.py prepare-data` | Download RIR and ESC-50 noise datasets |
| `uv run python main.py create-config` | Generate `config.yaml` from `default_config.yaml` |
| `uv run python main.py train` | Run model training |
| `uv run python main.py all` | Full pipeline (data + config + train) |

### Options

```
--user-config PATH    Path to user config (default: ./default_config.yaml)
--config-path PATH    Path to generated training config (default: ./config.yaml)
```

## Testing Your Model

```bash
# Batch test against generated samples
uv run python test_model.py

# Test a specific audio file
uv run python test_model.py path/to/audio.wav

# Live microphone test (requires pyaudio)
uv run python test_model.py --live
```

## Output

Trained models are saved to `trained_models/<model_name>/`:

```
trained_models/hey_tars_v1/
├── model/
│   ├── hey_tars_v1.onnx      # Inference-ready ONNX model
│   └── hey_tars_v1.pt        # PyTorch checkpoint
├── features/                  # Extracted audio features
└── training_artifacts/
    ├── graphs/                # Training performance plots
    ├── checkpoints/           # Training checkpoints
    └── training_debug/        # Debug logs
```

## Using Your Model

```python
from nanowakeword import NanoInterpreter

interpreter = NanoInterpreter.load_model("trained_models/hey_tars_v1/model/hey_tars_v1.onnx")
key = list(interpreter.models.keys())[0]

# Feed 16kHz mono int16 audio chunks (1280 samples = 80ms)
score = interpreter.predict(audio_chunk).get(key, 0.0)
if score > 0.5:
    print("Wake word detected!")
```

## Tips for Good Wake Words

- **Use 2–3 syllables** — single syllables like "TARS" have too many rhymes
- **Avoid common words** — "computer", "hello" will cause false positives
- **Include hard negatives** — add sound-alike phrases to `custom_negatives`
- Good examples: "Hey TARS", "Athena", "Celeste", "Aurora"

## Acknowledgements

This project is built on top of [NanoWakeWord](https://github.com/arcosoph/nanowakeword) by [Arcosoph](https://github.com/arcosoph). The training pipeline was adapted from their official Colab notebook into a standalone UV project for easier local development and reproducibility.

## License

This project follows the license of the upstream [NanoWakeWord](https://github.com/arcosoph/nanowakeword) library.
