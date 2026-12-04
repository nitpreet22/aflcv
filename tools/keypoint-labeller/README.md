# Keypoint labelling page

`index.html` is the labelling page for the AFL ground keypoints (see `docs/keypoint-labelling.md`).
It reads `frames.json`, `schema.json` and `frames/*.jpg` next to it: the folder
`footylab keypoints frames` writes. It saves each frame's label to the hosting artifact's `db` store
(collection `labels`, one document per frame id), or to the browser's local storage when there is
no store.

To label a new batch:
1. Run `footylab keypoints frames ... --out <dir>`.
2. Put `index.html` beside `frames.json`, with the images under `frames/`.
3. Publish the folder as a claude.ai artifact with the `db` and `downloads` capabilities.

To build the dataset, read the labels back (the page's "Download labels", or the store's `labels`
collection saved as one JSON per frame) and run `footylab keypoints export`.
