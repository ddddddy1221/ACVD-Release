Pass the directory containing these entries as --data:

cifar100-lt, cifar100: cifar-100-python/
cifar10-lt:           cifar-10-batches-py/
imagenet-lt, imagenet: train/<synset>/ and val/<synset>/
places-lt:             train/<scene>/ and val/<scene>/
inat18:                train_val2018/ (train and validation lists)
cub:                   CUB_200_2011/images/ and the official metadata files
aircraft:              fgvc-aircraft-2013b/data/ with images/ and annotation lists

Training and evaluation lists for ImageNet-LT, Places-LT and iNaturalist 2018
are relative to the corresponding image root. They contain no images.
ImageNet uses the curated v2 mapping (107 families). Places uses the audited
16 scene families. iNaturalist uses 1,120 biological groups.
CUB defaults to a common-name grouping, not a verified biological taxonomy.
Override with --taxonomy mapping.json (a zero-based fine_to_coarse vector).
Aircraft uses variant and family annotations from the training split.
The default Aircraft split is trainval/test and overall accuracy is per-class.

For a quick check, use smoke --ephemeral to keep only the reports. Large-image
smoke tests use three eligible training families and at most 16 evaluation
images. Only these families have cached fits. Smoke accuracy is not a result.
Full training uses the whole split. Large-image banks are memory-mapped under
--output and can require hundreds of GiB for ImageNet-1K; use a large volume.

The built-in Stage 1 recipe trains three fixed-route experts with balanced
expert losses, a family head and consistency. It does not retrain the legacy
memory or controller. Historical read-only fusion is restored for compatible
trusted Stage 1 checkpoints. Keep the same taxonomy and data layout at eval.
