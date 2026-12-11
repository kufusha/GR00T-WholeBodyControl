## BrainCo Revo2 ハンド付きで GEAR-SONIC を起動する

以下のディレクトリの構造は、個人PCの環境になります。注意してください。

手順 1〜3 を順番に実行する。各プロセスを起動したターミナルは開いたままにし、次の手順は別のターミナルで実行する。

### 1. G1 内蔵 PC でハンドサーバーを起動する

Ubuntu PC のターミナルから G1 内蔵 PC に SSH 接続する。

```bash
ssh unitree@192.168.123.164
```

SSH 接続先の G1 内蔵 PC で実行する。

```bash
cd ~/brainco_hand_service
sudo ./bin/brainco_hand_server -n eth1
```

### 2. Ubuntu PC で GEAR-SONIC を起動する

Ubuntu PC の新しいターミナルで実行する。

```bash
cd ~/kufusha/g1_hands/GR00T-WholeBodyControl/gear_sonic_deploy

export TensorRT_ROOT="$HOME/opt/tensorrt-10.13.3"
source scripts/setup_env.sh

./target/release/g1_deploy_onnx_ref \
  enx04ab18f9b8d7 \
  policy/release/model_decoder.onnx \
  reference/example/ \
  --obs-config policy/release/observation_config.yaml \
  --encoder-file policy/release/model_encoder.onnx \
  --planner-file planner/target_vel/V2/planner_sonic.onnx \
  --input-type zmq_manager \
  --output-type zmq \
  --zmq-host localhost
```

`enx04ab18f9b8d7` は Ubuntu PC で G1 に接続するネットワークインターフェース名。別の PC を使う場合は `ip -br link` で確認して置き換える。

### 3. Ubuntu PC で PICO Manager を起動する

Ubuntu PC のさらに別のターミナルで実行する。

```bash
cd ~/kufusha/g1_hands/GR00T-WholeBodyControl
source .venv_teleop/bin/activate

python gear_sonic/scripts/pico_manager_thread_server.py \
  --manager \
  --vis_vr3pt
```


# Documentation

This directory contains the source code for the GR00T-WholeBodyControl documentation website.

## Building Locally

### Prerequisites

Install the required Python packages:

```bash
pip install sphinx sphinx-book-theme sphinx-design sphinxemoji \
            autodocsumm sphinxcontrib-bibtex myst-parser \
            sphinx-copybutton
```

### Build the Documentation

```bash
cd docs
make html
```

The built documentation will be in `build/html/`. Open `build/html/index.html` in your browser.

### Live Preview

Start a local web server to preview:

```bash
cd build/html
python -m http.server 8000
```

Then open http://localhost:8000

### Clean Build

To remove all built files and rebuild from scratch:

```bash
make clean
make html
```

## Deployment

The documentation is automatically built and deployed to GitHub Pages when changes are pushed to the `main` branch via the GitHub Actions workflow at `.github/workflows/docs.yml`.

The live documentation will be available at:
**https://nvlabs.github.io/GR00T-WholeBodyControl/**

## Documentation Structure

- `source/` - All documentation source files
  - `conf.py` - Sphinx configuration
  - `index.rst` - Main landing page
  - `_static/` - Static assets (CSS, images, logos)
  - `tutorials/` - Tutorial pages
  - `getting_started/` - Getting started guides
  - `user_guide/` - User guide
  - `api/` - API reference
  - `resources/` - Additional resources

## Writing Documentation

- Use Markdown (`.md`) or reStructuredText (`.rst`) files
- Markdown is recommended for simplicity
- Place new files in the appropriate subdirectory
- Update `index.rst` to add new sections to the navigation

## Theme

The documentation uses the `sphinx_book_theme` with NVIDIA branding, matching the Isaac Lab documentation style.
