# Anima artist-pair training, rank 32, 200,000 steps

From Windows CMD in the repository root, after tagging finishes:

```bat
tools\train_anima_artist_200k.cmd
```

The launcher checks for the completed OppaiOracle cache, writes/verifies the
local model asset manifest, verifies/reuses the existing rank-32 SVD initializer,
then starts training. It downloads nothing. Anima, VAE, Qwen and tokenizer paths
come from `tools/prepare_anima_artist_training.py`; the initializer comes from
the local pretrained `snapref_v2a.safetensors`. The saved experiment adapters
are not used as initialization.

The [run profile](../configs/anima_style_artist_p20_r32_200k_local.json) uses:

| Setting | Value |
|---|---|
| Dataset | Shards 0–101, 12,745 qualifying artists, 289,767 images before preprocessing/duplicate rejection |
| Pairing | Shuffled artist cycles; same artist and at most 365 days apart |
| Initialization | Original SnapRef v2a, SVD-compressed to reference rank 32 and target rank 32; alpha 32 for each |
| Precision | Frozen base/VAE BF16; both LoRA branches and instruction FP32; no quantization |
| Objective | Velocity L2 only; reference present throughout |
| Image geometry | 512² total pixel budget, aspect buckets, no upscaling, matching the offline tags |
| Batch / accumulation | 1 / 1 |
| Optimizer | AdamW8bit, LR 3e-5, weight decay 0.01, gradient clip 1 |
| Schedule | 1,000 warmup steps, five decaying cosine cycles, minimum LR ratio 0.01 |
| Duration | 200,000 optimizer steps |
| Tags | Offline OppaiOracle V1.1, general only, threshold 0.75; shuffled per use, Beta(5,2) tag retention |
| Saves / previews | Every 300 steps, keep three checkpoints; three random A/B previews, 30 denoising steps |
| Memory | Checkpoint all DiT blocks with checkpoint-input CPU offload; Qwen on CPU |
| Compilation | Per-block DiT Inductor; external FlashAttention for self/cross attention |

The broader noise profile is `progress_logit_normal`, mean -2.36 and std 1.3:

| Noise sigma | Probability |
|---|---:|
| Below 50% | 3.47% |
| 50–70% | 8.76% |
| 70–90% | 32.79% |
| 90–100% | 54.98% |

Sigma is `1 - sigmoid(N(-2.36, 1.3))`. The distribution has a continuous tail
over the whole trajectory, with no interior cutoff.

## Online latents and duplicate filtering

No full-dataset latent cache is built or loaded. The frozen VAE encoder remains
on the training GPU; its decoder stays on CPU for previews. A and B are encoded
one image at a time under `no_grad`, and the existing CPU classifier checks the
resulting clean latents at score 0.95. Rejected candidates are skipped before
Qwen and denoiser work. Accepted latents are reused by the loss path, without a
second encode. The loader still enforces artist/date constraints.

Rejected candidates count toward the consumed dataset-batch position but do
not advance gradient accumulation, the optimizer, scheduler or training step.
The existing consecutive-rejection bound prevents an endless rejection loop.
The classifier's memory is bounded; latents are not retained across batches.

Random previews can pick unrelated artists to assess transfer. They use the same
image preprocessing, an ephemeral reference K/V cache, and CPU VAE decoding.
The resident encoder is preserved for the next training batch.

## Resume

Output is isolated in `work/anima-artist-p20-r32-200k/run`. The first launch starts
a fresh optimizer, scheduler and step counter from the SVD initializer. Repeating
the command resumes the latest completed checkpoint in this output directory.
`resume_data_mode=reseed` retains optimizer/scheduler state and starts a fresh
data sequence without replaying previous batches. Keep max_steps unchanged when
resuming this scheduled run.

Only tiny random models are used for local verification. The full 2B run and
its peak VRAM/throughput are not benchmarked by the preparation step.

## Colab with Google Drive inputs

Use [`tools/colab/anima_style_setup.ipynb`](../tools/colab/anima_style_setup.ipynb)
on the updated `style_loss` branch. It reads the same rank-32 profile and stages
the dataset on Colab SSD, with online target tagging, VAE encoding and classifier
filtering. CSP JPEG cleanup is disabled and no CSP weights are needed. Attention
uses PyTorch SDPA instead of the separate `flash-attn` package. Schedule,
tag retention, bucket geometry and checkpoint CPU offload follow the local run.

The default input is `MyDrive/moss-training/danbooru-artists-512.tar`, manually
packed from the whole resized-image folder. It may include hidden indexes such
as `.download-index` or `.source-index`, progress files, and nested
`shards/NNNNN/images.tar` (numbered shard tar files are also recognized).
Every detected complete shard is used, with no fixed shard-number cutoff.
A preselected p20 index or a tar made with the
packer is not required. Flat images and existing portable packs remain usable.
Both the outer tar and inner shard tars must be uncompressed for direct offsets.
Flat images without shard labels are treated as an already supplied shard
subset; the summary reports their count because their original shard numbers
cannot be inferred from an arbitrary folder layout.

`tools/colab/prepare_artist_archive.py` copies the outer tar to SSD once, ignores
download scratch and temporary shard directories, and inventories numeric post
IDs across all detected complete shards.
It records absolute byte offsets into the outer tar for nested images; inner
tars and JPEGs are not extracted or copied separately. Stored bucketed image
bytes are not resized or re-encoded. Keep the source archive unchanged across
Colab runtime resets so the rebuilt index remains stable for resume.

Preparation first checks checksum-verified embedded final indexes for artist
names and UTC Unix timestamps. A full source index also preserves its existing
metadata eligibility filters. If metadata is missing, it downloads the pinned
`nyanko7/danbooru2023/metadata/posts.json` from Hugging Face and parses it locally
for missing available post IDs. The fallback excludes multi-artist,
unknown/requested-artist, banned/deleted, and missing or timezone-less date
records. No original image shard is downloaded. The full metadata file is about
20.7 GB and is retained under
`MyDrive/moss-training/danbooru-artists-512-metadata/raw/<repo-key>/<revision>/metadata/posts.json`.
The Hugging Face SDK keeps its partial-download state alongside that file, so
interrupted transfers can resume. The raw file is shared across selections
using the same pinned revision. Parsing runs against the retained file and saves
compact matching records and byte-offset checkpoints under the same metadata
cache root. A parsing failure leaves the raw file available for retry or repair
without downloading it again; replacing the raw file invalidates old parser
results. Both raw data and parse checkpoints survive runtime resets. An embedded
source revision takes precedence; otherwise the requested metadata revision is
resolved and pinned once in that selection's cache.

Selection is recomputed from the images actually present, after image header
validation, hashing and exact byte deduplication. It keeps artists with at least
20 distinct unordered same-artist pairs within an inclusive 365-day window and
removes images without a valid partner. All detected complete shards are
counted. Actual resized dimensions replace original metadata dimensions. The
output is the trainer's existing `local_tar` index, with per-image SHA256 and a
`selection-summary.json` containing available/selected counts and artist reports.
Counts can differ from the earlier selected dataset in the table above.
The launch config records the prepared index checksum and selection settings;
changing the dataset requires a fresh run instead of silently resuming old state.

No tag-cache upload is needed. Setup replaces the manifest's old PixAI entry
with the local profile's `Bedovyy/OppaiOracle-V1.1-timm` tagger and downloads its
weights, timm config and tag labels automatically. It resolves and records the
model revision with the other assets. The notebook removes `tag_cache` from the
generated training config, so captions are generated during training without a
separate full-dataset tagging pass.

The tagger runs frozen in BF16 on the training GPU, on target A only, after
near-duplicate rejection. Reference B still has an empty caption. It uses its
configured 448x448 input, BGR/pad-114 preprocessing, general tags only at 0.75,
up to 256 tags, and the same per-use Beta(5,2) tag retention. Random previews
also tag their target online and retry images rejected by the geometry filters.
The tagger adds a forward pass and GPU memory; throughput has not been measured.

The Colab initializer uses SnapRef v2s PRE1 Style mode; the local launcher's v2a
initializer described above is unchanged. Model setup downloads the original
`snapref_v2s_pre1.safetensors` from
[`0ppxnhximxr/snapref-v2s`](https://huggingface.co/0ppxnhximxr/snapref-v2s), pinned
to `c6545c1c278fe15018c5a8bf3a23c6e99810a6cb`, and verifies SHA256
`95f91797827cbf5efd86e29fac5b2646df1505d46acb20f913877b3c9a429609`.
On the Colab CPU, `tools/compress_anima_snapref.py --mode style` sums the scaled
reference r128 and style r64 updates, then jointly SVD-compresses them to one
reference r32 LoRA. It compresses the target r64 to r32 separately and retains
the style-mode embedding. Truncation is approximate; the compression receipt
reports retained energy against the combined update. The resulting initializer
uses FP32 rank/alpha 32 for both streams and has no separate style branch.
No initializer upload is required. The FP8 inference variant is not used.

Training and previews use the existing two-stream forward pass: one reference
LoRA, one target LoRA, and one trainable reference-mode vector. Loss, optimizer,
noise distribution, schedule and sampling defaults are unchanged. Artist/date
pairing uses the newly qualified index with runtime geometry rejection instead
of the offline tag cache's prefiltered image roster.
Checkpoints retain mode provenance. The exporter writes these checkpoints for
the current SnapRef node's Style mode using just the merged reference adapter;
it does not restore the original r128 branch.

To reuse a merged v2s Style initializer from Drive, set `INIT_SOURCE` to its
`Path` and keep `INIT_IS_COMPRESSED=True`. For an original v2s adapter on Drive,
set that flag to `False` instead. Old v2a initializers are rejected by the input
validation cell. Edit the options cell for different Drive paths. No latent-cache tar, tagging
progress journal or separately uploaded tagger checkpoint is required. A metadata
validation cell checks the staged artist index, configured tagger asset and
initializer ranks before loading base models. The default Drive run folder
is `anima-artists-512-p20-v2s-r32-200k-online-tags-colab`; rerunning the launch cell resumes its latest
completed checkpoint, including optimizer and scheduler state.
