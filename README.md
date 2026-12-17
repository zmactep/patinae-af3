# AlphaFold 3 for Patinae

Run AlphaFold 3 in Patinae desktop using your GPU and **AF3 INT5 weights**.
You can predict from a sequence alone or [add an alignment](#protein-alignments)
from a local A3M file or an MMseqs2 server.

![Ubiquitin structures superimposed in Patinae with ubiquitin.a3m selected in the AlphaFold 3 panel](images/patinae-af3.png)

**Ubiquitin.** The prediction from a local A3M file (cyan) and the
[1UBQ crystal structure](https://www.rcsb.org/structure/1UBQ) (orange)
differ most at the C-terminus. The RMSD over all 76 Cα atoms is 1.72 Å.

## Run from source

The plugin requires a GPU with compute support for Metal, Vulkan or DirectX 12.
Building from source also requires stable Rust, a native linker and Git.
If you have the ZIP, skip to [Package and install](#package-and-install).

1. From the repository root, build the plugin.

   ```sh
   cargo xtask dist
   ```

2. Copy the compressed weights to `dist/af3/weights/af3-int5.tar.gz`.
   Rebuilding preserves the archive. The plugin checks its contents against
   the [tensor manifest](assets/tensors/layout.json).

3. In Patinae, open **Plugins**. Under **User**, add the library for your
   platform and click **Save**.

   | Platform | File |
   | --- | --- |
   | macOS | `dist/libpatinae_af3_plugin.dylib` |
   | Linux | `dist/libpatinae_af3_plugin.so` |
   | Windows | `dist/patinae_af3_plugin.dll` |

4. Check the installation in the Patinae command bar.

   ```pml
   af3 predict protein=ACDE protein=GGGG name=test_protein steps=5
   ```

   The command creates `test_protein` in **Objects**. It uses just five
   diffusion steps for a quick check. Omit `steps=5` for the default 200.
   If `af3` is missing, run `capabilities plugins` to check that it loaded.

To run a prediction from the sidebar, open **AF**, enter a sequence and
click **Predict**. Patinae opens the result as `af3_prediction` and stores
each atom's pLDDT in its B-factor field.

## Protein alignments

Each protein defaults to **Query only**. To add a multiple sequence alignment
(MSA), choose **A3M file** or **MMseqs2** in the **AF** panel. In commands,
put `a3m=PATH` or `mmseqs=URL` after the corresponding `protein=` field.
Only **MMseqs2** sends a sequence to a server.

### Local A3M

Set **A3M path** and leave the sequence blank to read the query from the
first record. In the command bar, omit `protein=`.

```pml
af3 predict a3m=/path/to/ubiquitin.a3m name=ubiquitin
```

Use a plain-text file up to 64 MiB. The query must have no gaps and must
match any sequence you enter for that chain. Use the panel for paths with spaces.

For a complex, give each aligned protein its own file. Here the first
record in `chain_a.a3m` must be `ACDE`. Chain B uses **Query only**.

```pml
af3 predict protein=ACDE a3m=/path/to/chain_a.a3m protein=GGGG
```

### MMseqs2

This command sends the ubiquitin sequence to the public ColabFold server
at `https://api.colabfold.com`. To use your own ColabFold-compatible server,
replace the URL in the command or in the panel's **Server** field.

```pml
af3 predict protein=MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG mmseqs=https://api.colabfold.com name=ubiquitin
```

The plugin downloads the alignment and runs the prediction locally. If a
connection, status check or download times out, it retries after 2 seconds,
then 4 seconds. Status checks and downloads reuse the original job ID.

## Patinae commands

Repeat `protein=` for each protein chain, even for identical sequences.
Use spaces only between fields. Patinae assigns polymer chain IDs in input order.

```pml
af3 predict protein=ACDE protein=ACDE
af3 predict protein=ACDE dna=ACGT rna=ACGU smiles=CCO
af3 predict protein=AKSK modification=A3:SEP crosslink=DSSO:A2-A4
```

Use **+ Add entity** in the panel for additional chains or ligands.
Prefer the panel for SMILES containing special characters such as `#`.

Specify each option at most once, in any order.

| Option | Default | Meaning |
| --- | --- | --- |
| `name=` | `af3_prediction` | Object name starting with a letter |
| `steps=` | `200` | Diffusion steps, 1–200 |
| `recycles=` | `0` | Extra trunk passes, 0–10 |
| `seed=` | `42` | Unsigned 32-bit random seed |

The plugin runs one job at a time and returns one structure per job.
It supports unpaired MSAs but no templates. The input must fit on your
GPU and contain at least four tokens.

### Standalone commands

| Command | Result |
| --- | --- |
| `af3` or `help af3` | Show syntax and examples |
| `af3 status` | Show progress or the last result |
| `af3 cancel` | Request cancellation of the running job |
| `af3 license` | Display the third-party code notice |

Use lowercase subcommands. If a sequence spells a command, specify the
type explicitly, as in `af3 predict protein=CANCEL`.

Older scripts can still use `af3 ACDE:GGGG, test_protein, 5, 0, 42`,
typed entities without `predict`, and `af3 --license`.

## Package and install

To install a ZIP built for your operating system and CPU architecture,
extract it into `~/.patinae/plugins/`. Copy your weights to
`~/.patinae/plugins/af3/weights/af3-int5.tar.gz`. Restart Patinae or add
the library in **Plugins**.

Build the ZIP from the repository root.

```sh
cargo xtask package
```

Share only `dist/patinae-af3-<platform>-<architecture>.zip`. It contains
the plugin and an empty `af3/weights/` directory. Your local `dist/`
directory may also contain private weights.

**Weights location.** Set `PATINAE_AF3_HOME` to the absolute path of the
directory containing `weights/` to use only that location. When the variable
is unset, the plugin searches Patinae's plugin directories for `af3/weights/`.
Only `cargo xtask dist` builds fall back to `dist/af3/weights/` in this checkout.

**One-off launch.** After `cargo xtask dist`, a POSIX shell can point
Patinae at the local build. Run this from the repository root with `patinae`
on your `PATH`. If `config.toml` lists user plugins explicitly, that list
overrides directory scanning. Add the library in **Plugins** instead.

```sh
PATINAE_PLUGIN_DIR="$PWD/dist" PATINAE_AF3_HOME="$PWD/dist/af3" patinae
```

## Development

Run `cargo build --release --locked` to build the native library in
`target/release/`. It embeds the WGSL shaders and lookup tables. This build
looks for weights via `PATINAE_AF3_HOME` or the standard plugin directories.

Run `cargo xtask` to list the development commands. The helper has its own
[manifest](xtask/Cargo.toml) and lockfile. To build against a local SDK,
pass `--patinae /path/to/Patinae` to `cargo xtask dist` or `cargo xtask package`.
The checkout must contain the revision pinned in [Cargo.toml](Cargo.toml).

| Location | Contents |
| --- | --- |
| `src/plugin.rs`, `src/plugin/`, `src/task.rs` | Panel, commands, job lifecycle and request validation |
| `src/model.rs`, `src/model/` | Input assembly, A3M and MMseqs2 alignments, trunk, diffusion and confidence |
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

For GPU tests, put the archive in `dist/af3/weights/`. The command skips
the standalone benchmark.

```sh
cargo test --locked --release --lib -- --ignored --skip pairformer::benchmark::run --test-threads=1
```

The demo runs all 48 Pairformer layers on the bundled 32-token input. Give
it a new private directory for the extracted weights and output buffers
(`result/pair.f32` and `result/single.f32`).

```sh
cargo xtask demo dist/af3/weights/af3-int5.tar.gz /path/to/new-demo
```

### Optional comparison with the WebGPU reference

`cargo xtask compare` requires Node.js and npm. It downloads the pinned
JavaScript reference and WebGPU runtime. Use a new private directory for
each run because it contains extracted weights and intermediate tensors.

```sh
# GPU pass profiles in profile.json (timestamp-query support, 5 GiB free)
cargo xtask compare dist/af3/weights/af3-int5.tar.gz /path/to/new-profile profile

# All layer traces and paired timings in trace/ and paired/ (55 GiB free)
cargo xtask compare dist/af3/weights/af3-int5.tar.gz /path/to/new-comparison
```
