# Mosaic data: gallery photos and input video

None of these files are in the repository. All commands below write into a data directory of your choice, called
`$DATA` (`prepare_gallery.py` uses `--out`, default `$BITCORE_DATA` or `./data`). Python needs numpy, Pillow,
requests and pyarrow; ffmpeg needs libx264 (the static build shipped with the `imageio-ffmpeg` pip package works:
`python3 -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"` prints its path).

## Gallery base images: Megalith-10m (Flickr public-domain / CC0 photos)

- Dataset: **Megalith-10m**, https://huggingface.co/datasets/madebyollin/megalith-10m
  (link list: 10 parquet shards `data/megalith-000{01..10}-of-00010.parquet`, 9,580,688 links in total; all are used).
- Images are fetched from Flickr's static CDN (`farmN.staticflickr.com`) as the 75x75 center-cropped square
  thumbnail (`_s.jpg` size suffix, about 7.5 KB each).
- License:
  - The link list is tagged `license: mit` in the Hugging Face dataset card (README front matter `license: mit`).
  - The images themselves, quoting the dataset card (README.md, "What is Megalith-10m?"):
    > Megalith-10m is a dataset of ~10 million links to Flickr images that were categorized as "photo" with license info of:
    > * No known copyright restrictions (Flickr commons), or
    > * United States Government Work, or
    > * Public Domain Dedication (CC0), or
    > * Public Domain Mark

    and: "I collected Megalith-10m for the purpose of training neural networks, but you're welcome to use
    Megalith-10m for whatever you want. Of course, I recommend conducting your own independent analysis of
    content and copyright status before using Megalith-linked images in Serious Projects."
    The card estimates that ~1-2% of the photos may in fact be copyright-constrained despite the metadata.
  - Per-image provenance (the Flickr photo page URL) is saved row-aligned in `*_urls.txt` next to every image file.
- Content: general real-world photos (landscapes, buildings, objects, events; many photos contain people, since
  US-government event photos are common). It is not a face dataset. No other image source is used.

### Processing (`prepare_gallery.py`)

Each thumbnail is downloaded into memory (raw JPEGs are never written to disk), converted to RGB, center-cropped to a
square, reduced with an integer BOX filter (75 -> 37) and then resized with LANCZOS to 32x32. Dropped: HTTP failures,
deleted photos (Flickr's "photo_unavailable" placeholder) and near-constant images (per-channel std < 4).
Requests are retried with exponential backoff and jitter (up to 7 attempts) on connection errors, HTTP 429 and 5xx.

The download runs in two steps:

1. `base`: a random 1,050,000 of the 2M links of shards 1 and 2 (seed 0) -> `$DATA/base32.npy`, shape
   **(951265, 32, 32, 3) uint8** (2.92 GB; 90.6% of the links tried), plus `base32_urls.txt` and a random
   5,000-image subset `base32_sample.npy`. About 8-9 GB of thumbnails are downloaded.
2. `extend`: every link not tried in `base` (the other 950,000 links of shards 1 and 2, plus shards 3..10 =
   8,530,688 links; the `base` selection is reproduced exactly by re-running the seed-0 shuffle), shuffled with
   seed 1, in resumable chunks of 5,000 links. Measured 2026-12-06 with 64 processes x 8 threads (512 connections):
   8,200,490 new images = **96.1%** of the links; dropped 328,229 deleted/unavailable (3.8%), 1,969 near-constant,
   0 network failures. It took 115.6 min (about 1,230 links/s) and about 65 GB of thumbnails.

Result: **`$DATA/base32_full.npy`, shape (9151755, 32, 32, 3) uint8 (28.1 GB)**, with row-aligned Flickr page URLs
in `base32_full_urls.txt` (all unique). Rows 0..951264 are exactly `base32.npy`; the remaining rows come from the
`extend` step in random (seed 1) link order. 9,151,755 is 95.5% of the 9,580,688 links.

Notes:
- While `extend` runs it rewrites a consolidated snapshot `base32_full.npy` (+ urls) atomically every ~2M new images
  and at the end. **The snapshots are not append-only**: chunks finish out of order, and a later snapshot inserts
  chunks that were missing earlier in the middle of the file, which moves every row after the first gap. Only use the
  final file for hashing and de-duplication (or re-create an intermediate snapshot exactly with
  `apps/dedup/rebuild_snapshot.py`, see `apps/dedup/README.md`).
- Keep the total concurrency (procs x threads) at about 400-500 or below. With 96x24 connections, connections from
  the downloading host started failing: the first 96 chunks of the measured run were made that way and kept only
  ~66% of their links instead of ~96%. They were kept as they are, so an exact re-run gives slightly more images.
- Peak disk use during `extend`: about 26 GB of chunks plus 2 x 28 GB for the snapshot being written.

Reproduce:
```bash
export DATA=/path/to/data
python3 -I apps/mosaic/prepare_gallery.py base --n 1050000 --shards 1,2 --procs 48 --out $DATA
rm -rf $DATA/chunks          # intermediates (keep $DATA/raw/ for the extend step)
# full set (needs base32.npy + base32_urls.txt; resumable: re-run the same command after an interruption)
python3 -I apps/mosaic/prepare_gallery.py extend --procs 64 --threads 8 --budget-sec 7200 --out $DATA
rm -rf $DATA/chunks_full $DATA/raw   # intermediates
```
Parquet shards are downloaded to `$DATA/raw/` automatically; the `extend` progress log is `$DATA/gallery_full.log`.

### De-duplicated base images (used by the final galleries)

`apps/dedup` finds near-duplicate photos in `base32_full.npy` (exact all-pairs pHash Hamming <= 40) and keeps one
photo per duplicate group: 9,151,755 -> **8,948,814** photos (`results/dedup_groups_full_T40.json`). The cleaned file
is made with
```bash
apps/dedup/run_dedup.sh $DATA/base32_full.npy 9151755 40          # writes $DATA/dedup/full_T40_keep.npy
python3 apps/dedup/apply_keep.py $DATA/base32_full.npy $DATA/dedup/full_T40_keep.npy $DATA/base32_clean.npy \
        --urls $DATA/base32_full_urls.txt
```

## Demo input video: Big Buck Bunny

- Source: Big Buck Bunny (c) 2008 Blender Foundation, https://peach.blender.org ,
  file https://download.blender.org/peach/bigbuckbunny_movies/big_buck_bunny_720p_h264.mov.zip
- License: **Creative Commons Attribution 3.0** (CC BY 3.0). Quote from https://peach.blender.org/about/
  ("License information"):
  > The results of the Peach open movie project has been licensed under the Creative Commons Attribution 3.0
  > license. This includes all the data we've published online and on the DVDs, and all of the contents on this
  > website. [...] In short, this means you can freely reuse and distribute this content, also commercially, for
  > as long you provide a proper attribution.

  Attribution shown in the demo: "Big Buck Bunny (c) copyright 2008, Blender Foundation / www.bigbuckbunny.org, CC BY 3.0".
- Clip: 00:07:00 - 00:07:20 (flying squirrel / fruit / spiky trap sequence: blue sky, green forest, fast motion),
  1280x720, 24 fps, **480 frames**, no audio.
  - `$DATA/input_clip.mp4` (h264, CRF 16)
  - `$DATA/input_clip_1280x720.rgb` (raw RGB24, 480 x 2,764,800 bytes = 1,327,104,000 bytes): the input of `mosaic`

Reproduce:
```bash
F=$(python3 -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")   # or F=ffmpeg
cd $DATA && mkdir -p video_raw && cd video_raw
curl -LO https://download.blender.org/peach/bigbuckbunny_movies/big_buck_bunny_720p_h264.mov.zip && unzip big_buck_bunny_720p_h264.mov.zip
cd ..
$F -y -ss 420 -i video_raw/big_buck_bunny_720p_h264.mov -t 20 -an -vf "scale=1280:720:flags=lanczos,fps=24" \
   -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -movflags +faststart input_clip.mp4
$F -y -i input_clip.mp4 -f rawvideo -pix_fmt rgb24 input_clip_1280x720.rgb
rm -rf video_raw
```
