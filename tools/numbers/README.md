# Training the small jersey-number classifier

How `footylab-numbers-mobilenet` (objects/number_classifier.py) was made, on Melbourne v GWS, round 1 2025.

1. **Crops.** `python tools/numbers/make_match_crops.py side` (and `behind_left`, `behind_right`) cuts every tracked
   player box 60 px and taller, once a second per track, with `objects.numbers.back_crop`. Decode at the tracking
   rate (10 fps): at 1 fps ffmpeg's fps filter hands back the frame about 0.4 s after its label, so the boxes land on
   the wrong frame. Merge the three `crops.json` files into `match10/all/crops.json`.
2. **Labels.** Qwen3-VL-4B-Instruct reads every crop on a GPU (tools/numbers/colab_read.py on a Colab L4: 159,812
   crops in about 2.3 h). Those reads also go into the warehouse with `footylab objects numbers --import-reads`.
3. **Dataset.** `python tools/numbers/make_dataset.py`: confident reads (p >= 0.9) label crops with their number;
   crops Qwen was unsure of are "not legible"; quarters 1-3 train, quarter 4 validates, crops near the owner's 197
   hand-labelled crops are left out so those stay an independent test.
4. **Training.** `colab_train.py` on a Colab T4 (about 25 minutes for both backbones), started with
   `colab exec -f colab_train.py` and watched by `watch_train.sh`, which stops the VM on ALL DONE or a cell error
   (`colab exec` doesn't return when a cell raises).
5. **Checkpoint.** Wrap the state dict as `{"backbone": "mobilenet", "state_dict": ...}` for `--number-model`.

Round 3 (aligned crops), on the 197 hand-labelled crops at p >= 0.9: 47 right, 2 wrong, 26 missed, 0 false reads;
16 of 19 numbered tracks right, 1 wrong (Qwen3-VL-4B: 46 / 5 / 24 / 2, tracks 12 / 3). About 500 crops a second on
4 CPU cores; a whole match with video decoding takes about an hour.
