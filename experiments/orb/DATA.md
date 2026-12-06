# Data for experiments/orb (downloaded 2026-12-06)

## KITTI Visual Odometry / SLAM benchmark (used)
- Grayscale images: `https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_gray.zip`.
  The file is 23,166,524,501 bytes, and its S3 Last-Modified date is 2018-05-11.
- Ground-truth poses: `https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip`.
  The file is 1,309,620 bytes. It holds the poses for sequences 00-10.
- Benchmark page: https://www.cvlibs.net/datasets/kitti/eval_odometry.php
- License, quoted from https://www.cvlibs.net/datasets/kitti/ on 2026-12-06:
  > "All datasets and benchmarks on this page are copyright by us and published under the Creative Commons Attribution-NonCommercial-ShareAlike 3.0 License. This means that you must attribute the work in the manner specified by the authors, you may not use this work for commercial purposes and if you alter, transform, or build upon this work, you may distribute the resulting work only under the same license."

  In short, the license is **CC BY-NC-SA 3.0**. Derived files, such as the descriptors and protocol files in `$ORB_DATA`, fall under the same terms and must not be used commercially.
- Citation: A. Geiger, P. Lenz, R. Urtasun, "Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite", CVPR 2012.
- Sequences used: 00, 02, 05 and 06, which have real loop closures. Only the left grayscale camera (`image_0`, 1241x376) is used.
- Pose format: each line is a 3x4 row-major matrix giving the camera-0 to world (first frame) transform. Translation is at (tx, ty, tz) = elements 3, 7, 11. The y axis points down.

## ORB-SLAM2 vocabulary (used for the BoW baseline)
- `https://github.com/raulmur/ORB_SLAM2/raw/HEAD/Vocabulary/ORBvoc.txt.tar.gz` (42,527,984 bytes; `ORBvoc.txt` 145,250,924 bytes).
  - It is a DBoW2 vocabulary with k=10 and L=6: 1,082,073 nodes (root included) and 971,814 words, of which 90,608 have idf = 0.
  - It uses TF-IDF weighting and L1 scoring.
- License: the vocabulary ships inside the ORB-SLAM2 repository. The README there says: "ORB-SLAM2 is released under a GPLv3 license". The DBoW2 code in its Thirdparty folder is BSD (3-clause, "Copyright (c) 2015 Dorian Galvez-Lopez").
  - The vocabulary file has no separate license, so treat it as **GPLv3** with the repository.
  - It is used here only as an input file. It is not redistributed or linked.
- According to the ORB-SLAM papers, the vocabulary was trained offline by the ORB-SLAM authors on a generic image set that is not KITTI. Mur-Artal & Tardós (ICRA 2014) report Bovisa 2008-09-01. This was not re-verified, but either way the vocabulary was not trained on the evaluation sequences.

## Download and layout

`$DATA` is any directory with enough space; the scripts read `ORB_DATA` (default `$BITCORE_DATA/orb/data`).

```bash
R=$DATA/orb/raw; mkdir -p $R/poses_x $R/kitti $R/vocab $DATA/orb/data; cd $R
curl -O https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_gray.zip
curl -O https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip
(cd poses_x && unzip ../data_odometry_poses.zip)
(cd kitti && unzip ../data_odometry_gray.zip 'dataset/sequences/0[0256]/image_0/*' 'dataset/sequences/0[0256]/*.txt')
# ORB-SLAM2 vocabulary (GPLv3), only needed for the BoW baseline; not part of this repository
(cd vocab && curl -LO https://github.com/raulmur/ORB_SLAM2/raw/HEAD/Vocabulary/ORBvoc.txt.tar.gz && tar xzf ORBvoc.txt.tar.gz)
```

* Raw downloads: `$DATA/orb/raw/`.
* Derived data: `$DATA/orb/data/` (= `ORB_DATA`), written by `extract_orb.py`, `make_protocol.py`, `bow.py` and
  `bf.py`.

## Derived files (`$ORB_DATA`, SS = 00/02/05/06)

All binaries are little-endian and have no header.

| file | format |
|---|---|
| `desc_SS.bin` | n x 32 uint8. Each ORB descriptor is stored exactly as OpenCV returns it (bit i is byte i>>3, bit i&7). Rows are stored frame by frame. |
| `frame_SS.u32` | n uint32: the frame id of each descriptor row. |
| `kp_SS.f32` | n x 4 float32: x, y, octave, angle (degrees, OpenCV convention). |
| `poses_SS.txt` | A copy of the KITTI GT poses: a 3x4 row-major camera-0-to-world matrix per line. |
| `frames_SS.tsv` | frame, first_desc_row, n_desc, tx, ty, tz. The tsv has a header row. |
| `protocol_SS.json` | The split S, the map and query frame ranges, the map and query descriptor-row ranges, and counts. |
| `gt_SS.tsv` | query_frame, is_positive, n_map_within, map_frames_within (ranges `a-b,c-d`), nearest_map_frame, nearest_dist_m, heading_diff_deg, n_map_within10. |
| `bf_top2_SS.bin` | One record per query descriptor, covering **all** query descriptors: 5 x uint32 = query_desc_row, map_row1, d1, map_row2, d2. Rows are global rows of `desc_SS.bin`. Exact lexicographic (distance, row) top-2, so **ties go to the lowest map row**. This is the `ref=` file of `orb_reloc`. |
| `bf_subset_SS.txt` | The 200 evenly spaced query frames used for the single-frame latency runs. |
| `orbvoc.npz` | ORBvoc.txt parsed into arrays: nodes, children, node to word, idf. |
| `gpu_reloc_SS.tsv` | `orb_reloc out=`: query_frame, best_map_frame, votes, second_votes, n_desc, n_matches (header row). |

ORB settings are `cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=8, edgeThreshold=31, patchSize=31,
fastThreshold=20, WTA_K=2)` with HARRIS scoring, run on the left camera `image_0` (1241x376). This is plain OpenCV
ORB; ORB-SLAM's grid/octree keypoint distribution is not used.
