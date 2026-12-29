#!/usr/bin/env bash
# Idempotent build of everything the graph baselines need; steps already done are skipped (run.py calls it before
# every run, so a fresh checkout needs no separate setup).
#   bash baselines/setup_envs.sh [models...]      (default: all models in official.json)
# Layout ($GNN_ENV_ROOT, default work/baselines_env relative to the current directory):
#   tf1/     Python 3.8 + nvidia-tensorflow 1.15.5 (NVIDIA's TF1 build for Ampere GPUs; Text GCN, TextING);
#            if that build is unavailable or sees no GPU: tf1cpu/ (micromamba Python 3.7 + tensorflow 1.15.5, CPU).
#            The chosen interpreter is written to tf1.python.
#   torch/   Python 3.8 + torch 1.12.1+cu113 + dgl-cuda11.3 0.9.1post1 (HyperGAT, DADGNN, HGAT)
#   nltk_data/, assets/ (GloVe 6B-300d, also in word2vec text format), repos/<model>/ (official files at the pinned
#   commit of official.json + <model>/official.patch applied; repos/<model>/.patch_sha identifies the patch)
# Needs curl, patch, bzip2 and python3 on the PATH; uses `uv` from the PATH or installs it under $GNN_ENV_ROOT.
# $GNN_SETUP_GPU: GPU index used to test the GPU TensorFlow build (default 0).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${GNN_ENV_ROOT:-work/baselines_env}
mkdir -p "$ROOT"
ROOT=$(cd "$ROOT" && pwd)
export UV_CACHE_DIR=$ROOT/uvcache UV_PYTHON_INSTALL_DIR=$ROOT/pythons
log() { echo "[setup $(date -u +%T)] $*"; }
# one setup at a time (parallel runs): concurrent pip / micromamba installs would corrupt the environments
exec 9>"$ROOT/.setup.lock"
flock 9

UV=$(command -v uv || true)
if [ -z "$UV" ]; then
  UV=$ROOT/uvbin/uv
  [ -x "$UV" ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ROOT/uvbin" UV_NO_MODIFY_PATH=1 sh
fi

# ---- TF1 env (Text GCN, TextING) -------------------------------------------------------------------------------
if [ ! -s "$ROOT/tf1.python" ]; then
  log "building tf1 (nvidia-tensorflow 1.15.5, py3.8)"
  ok=0
  if "$UV" venv -q --allow-existing -p 3.8 "$ROOT/tf1" \
     && "$UV" pip install -q --python "$ROOT/tf1/bin/python" --index-strategy unsafe-best-match \
          --extra-index-url https://pypi.ngc.nvidia.com "nvidia-tensorflow==1.15.5+nv22.12" \
     && "$UV" pip install -q --python "$ROOT/tf1/bin/python" "scipy==1.7.3" "scikit-learn==0.24.2" "nltk==3.6.7" \
          "networkx==2.6.3" tqdm "protobuf<3.21" \
     && CUDA_VISIBLE_DEVICES=${GNN_SETUP_GPU:-0} "$ROOT/tf1/bin/python" -c \
          "import tensorflow as tf, sys; sys.exit(0 if tf.test.is_gpu_available() else 1)"; then
    ok=1
    echo "$ROOT/tf1/bin/python" > "$ROOT/tf1.python"
  fi
  if [ $ok = 0 ]; then
    log "GPU TF1 build unavailable -> CPU tensorflow 1.15.5 (py3.7, micromamba); the official Text GCN script runs on the CPU too"
    [ -x "$ROOT/bin/micromamba" ] || curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$ROOT" bin/micromamba
    [ -x "$ROOT/tf1cpu/bin/python" ] || MAMBA_ROOT_PREFIX="$ROOT/mamba" "$ROOT/bin/micromamba" create -q -y -p "$ROOT/tf1cpu" -c conda-forge python=3.7 pip
    "$ROOT/tf1cpu/bin/pip" install -q tensorflow==1.15.5 "numpy<1.19" "scipy<1.6" "scikit-learn<0.24" "nltk==3.6.7" \
      "networkx<2.7" "protobuf<3.21" tqdm
    echo "$ROOT/tf1cpu/bin/python" > "$ROOT/tf1.python"
  fi
fi
log "tf1 python: $(cat "$ROOT/tf1.python")"

# ---- torch env (HyperGAT, DADGNN, HGAT) ------------------------------------------------------------------------
# dgl-cuda11.3 0.9.1post1 comes from the dglteam conda channel (the same release as the dgl-cu113 pip wheel); its
# site-packages are unpacked into the venv. That build links the CUDA 11 runtime / cuBLAS / cuSPARSE / cuRAND
# dynamically (RPATH $ORIGIN/../../.. = <venv>/lib); NVIDIA's pip packages provide those libraries (same sonames,
# CUDA 11 minor-version compatible), symlinked into <venv>/lib.
if ! "$ROOT/torch/bin/python" -c "import torch, dgl, gensim, sklearn, nltk, pandas, networkx, jieba" 2>/dev/null; then
  log "building torch (torch 1.12.1+cu113, dgl-cuda11.3 0.9.1post1, py3.8)"
  "$UV" venv -q --allow-existing -p 3.8 "$ROOT/torch"
  "$UV" pip install -q --python "$ROOT/torch/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu113 \
    "torch==1.12.1+cu113" "numpy==1.21.6" "scipy==1.7.3" "scikit-learn==0.24.2" \
    "gensim==3.8.3" "nltk==3.6.7" "pandas==1.3.5" "networkx==2.6.3" tqdm jieba requests gdown psutil \
    "nvidia-cuda-runtime-cu11==11.7.99" "nvidia-cublas-cu11==11.10.3.66" "nvidia-cusparse-cu11==11.7.4.91" \
    "nvidia-curand-cu11==10.2.10.91"
  site=$("$ROOT/torch/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  tmp=$ROOT/dgl_dl; rm -rf "$tmp"; mkdir -p "$tmp"
  curl -fsSL --retry 5 -o "$tmp/dgl.tar.bz2" \
    https://conda.anaconda.org/dglteam/linux-64/dgl-cuda11.3-0.9.1post1-py38_0.tar.bz2
  tar -xjf "$tmp/dgl.tar.bz2" -C "$tmp" lib/python3.8/site-packages
  cp -r "$tmp/lib/python3.8/site-packages/." "$site/"
  for so in libcudart.so.11.0 libcublas.so.11 libcublasLt.so.11 libcusparse.so.11 libcurand.so.10; do
    lib=$(find "$site/nvidia" -name "$so" | head -1)
    [ -n "$lib" ] || { log "missing $so in the nvidia pip packages"; exit 1; }
    ln -sf "$lib" "$ROOT/torch/lib/$so"
  done
  rm -rf "$tmp"
  "$ROOT/torch/bin/python" -c "import torch, dgl; print('torch', torch.__version__, 'dgl', dgl.__version__)"
fi

# ---- NLTK data --------------------------------------------------------------------------------------------------
if [ ! -f "$ROOT/nltk_data/.ok" ]; then
  "$(cat "$ROOT/tf1.python")" -c "
import nltk, sys
ok = all(nltk.download(p, download_dir='$ROOT/nltk_data', quiet=True) for p in ('stopwords', 'punkt', 'wordnet', 'omw-1.4'))
sys.exit(0 if ok else 1)" && touch "$ROOT/nltk_data/.ok"
fi

# ---- GloVe 6B-300d ----------------------------------------------------------------------------------------------
mkdir -p "$ROOT/assets"
if [ ! -s "$ROOT/assets/glove.6B.300d.txt" ]; then
  log "downloading GloVe 6B"
  tmp=$ROOT/glove_dl; mkdir -p "$tmp"
  curl -fL --retry 5 -o "$tmp/glove.6B.zip" https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip \
    || curl -fL --retry 5 -o "$tmp/glove.6B.zip" https://nlp.stanford.edu/data/glove.6B.zip
  # Python's zipfile (no unzip binary needed)
  "$ROOT/torch/bin/python" -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extract('glove.6B.300d.txt', sys.argv[2])" \
    "$tmp/glove.6B.zip" "$tmp"
  mv "$tmp/glove.6B.300d.txt" "$ROOT/assets/glove.6B.300d.txt"
  rm -rf "$tmp"
fi
if [ ! -s "$ROOT/assets/glove.6B.300d.w2v.txt" ]; then
  # word2vec text format (header "<words> <dim>"), as gensim.KeyedVectors.load_word2vec_format expects (DADGNN)
  { echo "$(wc -l < "$ROOT/assets/glove.6B.300d.txt") 300"; cat "$ROOT/assets/glove.6B.300d.txt"; } > "$ROOT/assets/glove.6B.300d.w2v.part"
  mv "$ROOT/assets/glove.6B.300d.w2v.part" "$ROOT/assets/glove.6B.300d.w2v.txt"
fi

# ---- official code at the pinned commits + our patches ----------------------------------------------------------
models=("$@")
[ ${#models[@]} -gt 0 ] || models=($(python3 -c "import json, sys; print(' '.join(json.load(open(sys.argv[1]))))" "$HERE/official.json"))
for m in "${models[@]}"; do
  patch_file=$HERE/$m/official.patch
  sha=$(sha1sum "$patch_file" | cut -c1-12)
  dst=$ROOT/repos/$m
  [ "$(cat "$dst/.patch_sha" 2>/dev/null)" = "$sha" ] && continue
  read -r repo commit files < <(python3 -c "
import json, sys; d = json.load(open(sys.argv[1]))[sys.argv[2]]
print(d['repo'].replace('https://github.com/', ''), d['commit'], ' '.join(d['files']))" "$HERE/official.json" "$m")
  pristine=$ROOT/repos/$m.pristine
  if [ ! -f "$pristine/.ok" ]; then
    rm -rf "$pristine"; mkdir -p "$pristine"
    for f in $files; do
      mkdir -p "$pristine/$(dirname "$f")"
      curl -fsSL --retry 5 -o "$pristine/$f" "https://raw.githubusercontent.com/$repo/$commit/$f"
    done
    touch "$pristine/.ok"
  fi
  rm -rf "$dst"; cp -r "$pristine" "$dst"; rm -f "$dst/.ok"
  (cd "$dst" && patch -p1 -s < "$patch_file")
  echo "$sha" > "$dst/.patch_sha"
  log "$m: $repo@${commit:0:7} + official.patch ($sha)"
done
log "done"
