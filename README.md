# AlphaFold 3 for Patinae

This desktop plugin runs a prediction locally on the GPU and opens the result in
Patinae. The plugin is a single native library. It embeds its WGSL shaders and
lookup tables. You supply the model weights.

## Run from source

You need Patinae desktop, a GPU with a compute-capable Metal, Vulkan or DirectX 12
driver, a current stable Rust toolchain, a native linker and Git. Run the Cargo
commands from the repository root.

1. Build the release library and stage it in `dist/`. Cargo fetches dependencies
   on the first build.

   ```sh
   cargo xtask dist
   ```

2. Put your **AF3 INT5** archive at `dist/af3/weights/af3-int5.tar.gz`.
   Leave it compressed. If the file is already there, rebuilding preserves it.
   The plugin verifies the shards against [the tensor manifest](assets/tensors/layout.json).
   Renaming a different checkpoint will not convert it to this format.

3. Open **Plugins** in Patinae, add the library printed by the build under
   **User** and click **Save**. Choose the file for your platform.

   | Platform | File |
   | --- | --- |
   | macOS | `dist/libpatinae_af3_plugin.dylib` |
   | Linux | `dist/libpatinae_af3_plugin.so` |
   | Windows | `dist/patinae_af3_plugin.dll` |

4. Click **AF** in the sidebar. Enter a sequence, use **+ Add entity** for
   additional chains or ligands, then click **Predict**. The structure appears
   as `af3_prediction` by default. Per-atom pLDDT is stored in the B-factor field.

For a one-off launch with automatic plugin discovery, use the following command
in a POSIX shell. Replace `patinae` with the path to the desktop executable if
it is outside your `PATH`. An explicit user plugin list in `config.toml` takes
precedence over directory scanning. In that case use the **Plugins** dialog.

```sh
PATINAE_PLUGIN_DIR="$PWD/dist" PATINAE_AF3_HOME="$PWD/dist/af3" patinae
```

## Patinae commands

Enter commands in the Patinae command bar. To predict **two protein chains**,
repeat `protein=` once per chain. This five-step installation check creates
`test_protein` with chain A (`ACDE`) and chain B (`GGGG`).

```pml
af3 predict protein=ACDE protein=GGGG name=test_protein steps=5
```

Repeat the same sequence for identical chains. Each occurrence creates a new
chain. Write each sequence without spaces and separate fields with spaces.

```pml
af3 predict protein=ACDE protein=ACDE
af3 predict protein=ACDE dna=ACGT rna=ACGU smiles=CCO
af3 predict protein=AKSK modification=A3:SEP crosslink=DSSO:A2-A4
```

Polymer chains receive IDs in input order. In the panel, use **+ Add entity**
for each additional chain. Prefer the panel for SMILES with command bar
metacharacters such as `#`.

Add any of these options in any order, at most once per prediction.

| Option | Default | Meaning |
| --- | --- | --- |
| `name=` | `af3_prediction` | Object name, starting with a letter |
| `steps=` | `200` | Diffusion steps, 1–200 |
| `recycles=` | `0` | Extra trunk passes, 0–10 |
| `seed=` | `42` | Unsigned 32-bit random seed |

The plugin runs one job at a time. Each job produces one sample without
external alignments or templates. Inputs need at least four tokens. The
upper limit depends on the GPU.

### Standalone commands

| Command | Result |
| --- | --- |
| `af3` or `help af3` | Show syntax and examples |
| `af3 status` | Show progress or the last result |
| `af3 cancel` | Request cancellation of the running job |
| `af3 license` | Display the third-party code notice |

Use lowercase subcommands. The standalone commands take no extra arguments.
If `af3` is missing, run `capabilities plugins` to check whether the plugin loaded.

Older scripts can still use `af3 ACDE:GGGG, test_protein, 5, 0, 42`,
typed entities without `predict`, and `af3 --license`. For a sequence that
matches a command word, use the explicit form, e.g. `af3 predict protein=CANCEL`.

## Package and install

```sh
cargo xtask package
```

Extract the contents of `dist/patinae-af3-<platform>-<architecture>.zip` into
`~/.patinae/plugins/` on a machine matching the build platform and architecture.
The ZIP contains the library and an empty `af3/weights/` directory. Put your
archive in `~/.patinae/plugins/af3/weights/`, then restart Patinae or add the
library in **Plugins**. Keep the weights private. Share only the ZIP.

The plugin checks `PATINAE_AF3_HOME/weights` first if the variable is set.
Set it to the absolute path of the **af3** directory, one level above
`weights`. Otherwise it checks `af3/weights` under Patinae's standard plugin
directories. Only `cargo xtask dist` adds this checkout's `dist/af3` as a fallback.

## Development

To compile just the plugin, run `cargo build --release --locked`. The library
lands in `target/release/` by default. Use `PATINAE_AF3_HOME` or the standard
plugin directories for weights when loading this build directly.

`cargo xtask` lists the development commands. The helper has a separate
[manifest](xtask/Cargo.toml) and lockfile. Only the plugin library ships.
Both `cargo xtask dist` and `cargo xtask package` accept
`--patinae /path/to/Patinae` to fetch the SDK from a local Git checkout
containing the revision pinned in [Cargo.toml](Cargo.toml).

| Location | Contents |
| --- | --- |
| `src/plugin.rs`, `src/plugin/`, `src/task.rs` | Panel, commands, job lifecycle and request validation |
| `src/model.rs`, `src/model/` | Input assembly, trunk, diffusion and confidence |
| `src/gpu.rs`, `src/pairformer.rs`, `src/pairformer/` | Compute dispatch, 48-layer execution and buffer reuse |
| `src/weights.rs`, `src/weights/` | Archive verification, tensor packing and GPU upload |
| `src/shaders/` | WGSL grouped by stage |
| `assets/` | Chemistry tables and tensor metadata embedded at compile time |
| `xtask/` | Cargo tasks for staging, packaging and running benchmarks |
| `bench/` | Optional benchmarks, comparison tools and test inputs |

Run the regular checks without a GPU or weights.

```sh
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
cargo fmt --all -- --check
cargo test --locked --manifest-path xtask/Cargo.toml
cargo clippy --locked --manifest-path xtask/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path xtask/Cargo.toml -- --check
```

Run GPU tests with the archive in `dist/af3/weights/`. The standalone benchmark
uses its own inputs and runs separately.

```sh
cargo test --locked --release --lib -- --ignored --skip pairformer::benchmark::run --test-threads=1
```

To exercise all 48 Pairformer layers on the bundled 32-token input, choose a
new private output directory. It will contain extracted weights and the
`result/pair.f32` and `result/single.f32` output buffers.

```sh
cargo xtask demo dist/af3/weights/af3-int5.tar.gz /path/to/new-demo
```

### Optional comparison with the WebGPU reference

Only `cargo xtask compare` needs Node.js and npm. It downloads the pinned
JavaScript reference and WebGPU runtime into a new private directory.
Keep this directory private because it also holds extracted weights and
intermediate tensors. Choose one of the following runs.

```sh
# GPU pass profiles in profile.json (timestamp-query support, 5 GiB free)
cargo xtask compare dist/af3/weights/af3-int5.tar.gz /path/to/new-profile profile

# All layer traces and paired timings in trace/ and paired/ (55 GiB free)
cargo xtask compare dist/af3/weights/af3-int5.tar.gz /path/to/new-comparison
```
