set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command"]

# Cross-compile C# LazerCatalog into a single-file Windows x64 executable (requires .NET 8+ Runtime on Windows)
build-cs-win:
    dotnet publish catalog/LazerCatalog.csproj \
        -c Release \
        -r win-x64 \
        --no-self-contained \
        -p:PublishSingleFile=true \
        -p:IncludeNativeLibrariesForSelfExtract=true \
        -p:RollForward=Major \
        -p:DebugType=none \
        -p:DebugSymbols=false \
        -o catalog/publish/win-x64

# Preview osu!lazer score filter counts without writing manifest files
catalog-stats *args:
    dotnet run -c Release --project catalog/LazerCatalog.csproj -- stats {{args}}

# Export matching osu!lazer scores to manifest.jsonl and rejected.jsonl
catalog out="data/catalog" *args:
    dotnet run -c Release --project catalog/LazerCatalog.csproj -- export \
        --out "{{out}}" \
        {{args}}

# Inspect manifest decoding and Mod/time alignment without writing dataset binaries
prepare-inspect manifest="data/catalog/manifest.jsonl" *args:
    cargo run --release --manifest-path prepare/Cargo.toml -- inspect \
        --manifest "{{manifest}}" \
        {{args}}

# Process a manifest.jsonl with the Rust prepare pipeline and export the dataset to out
prepare manifest="data/catalog/manifest.jsonl" out="data/dataset" *args:
    cargo run --release --manifest-path prepare/Cargo.toml -- build \
        --manifest "{{manifest}}" \
        --out "{{out}}" \
        {{args}}

# Sync the locked Python / CPU PyTorch environment for trainer/
trainer-sync:
    uv sync --project trainer --locked

# Train the GRU + MDN cursor trajectory model on CPU (writes to runs/run_<timestamp> unless --run-dir/--run-name is passed)
train dataset="data/dataset" *args:
    uv run --project trainer --locked python trainer/train.py \
        --dataset "{{dataset}}" \
        {{args}}

# Evaluate held-out motion statistics for a trained run directory (e.g. just evaluate runs/exp1)
evaluate run_dir dataset="data/dataset" *args:
    uv run --project trainer --locked python trainer/evaluate.py \
        --run-dir "{{run_dir}}" \
        --dataset "{{dataset}}" \
        {{args}}

# Generate a Web preview trajectory from a trusted checkpoint and a Standard beatmap
preview checkpoint beatmap *args:
    uv run --project trainer --locked python trainer/preview.py "{{checkpoint}}" "{{beatmap}}" {{args}}

web_dir := "../osu-beatmap-preview/crates/osu-beatmap-preview-web"

# Build once after checking out the neural preview player
preview-build:
    npm --prefix "{{web_dir}}" ci
    npm --prefix "{{web_dir}}" run build:wasm
    npm --prefix "{{web_dir}}" run build

# Generate the trajectory and serve the prebuilt player
preview-web checkpoint beatmap: (preview checkpoint beatmap)
    npm --prefix "{{web_dir}}" start

# Export FP32 model.bin, feature_stats.json, model_meta.json, and reference_io.json for Rust/WASM
export run_dir dataset="data/dataset" *args:
    uv run --project trainer --locked python trainer/export.py \
        --run-dir "{{run_dir}}" \
        --dataset "{{dataset}}" \
        {{args}}

# Run full training -> evaluation -> export workflow into runs/<run_name>
train-all run_name="latest" dataset="data/dataset" *args:
    uv run --project trainer --locked python trainer/train.py --dataset "{{dataset}}" --run-dir "runs/{{run_name}}" {{args}}
    uv run --project trainer --locked python trainer/evaluate.py --run-dir "runs/{{run_name}}" --dataset "{{dataset}}"
    uv run --project trainer --locked python trainer/export.py --run-dir "runs/{{run_name}}" --dataset "{{dataset}}"
