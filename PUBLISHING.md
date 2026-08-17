# Publishing checklist

Recommended repository name: `image-watermark-toolkit`

Suggested GitHub description:

> Experimental invisible image watermarking with repeated payloads, error correction, and blind geometric synchronization.

Suggested topics:

`watermarking`, `image-watermarking`, `invisible-watermark`, `computer-vision`, `image-processing`, `provenance`, `pixelseal`, `pytorch`

## Before the first push

1. Review `LICENSE` and confirm the copyright-holder name.
2. Confirm no personal photos, model checkpoints, secrets, or private payload strings are staged:

```bash
git status --short
git grep -n -E 'DSC_[0-9]|/Users/|BEGIN.*PRIVATE|api[_-]?key|token'
```

3. Run:

```bash
python -m compileall -q src encode_watermark.py decode_watermark.py scripts
pytest -q
```

4. Optionally test one known positive image and one unwatermarked negative image locally.

## Create the repository with GitHub CLI

```bash
git init
git add .
git commit -m "Initial public release"
git branch -M main
gh repo create image-watermark-toolkit \
  --public \
  --source=. \
  --remote=origin \
  --push
```

If the repository already exists:

```bash
git remote add origin git@github.com:YOUR_USERNAME/image-watermark-toolkit.git
git push -u origin main
```

## Recommended GitHub settings

- Enable Issues.
- Enable private vulnerability reporting if available.
- Require pull requests before merging to `main` once more than one contributor is active.
- Require the `CI` workflow to pass before merging.
- Do **not** use Git LFS to publish the PixelSeal or SyncSeal model weights; keep model downloads pointed at the upstream publishers.
- Create a `v0.1.0` release only after a clean install has been tested from a fresh environment.
