# Image caption generation

[Interactive case study](https://daksh1511.github.io/flickr8k-image-captioning/) · [Request details by email](mailto:dakshmprajapati@utexas.edu?subject=Request%20for%20details%20%E2%80%93%20Image%20caption%20generation)

## Can a model beat borrowing a caption?

I trained a decoder to describe a photo, then compared it with a shortcut. Find a similar training image and reuse its first caption. Both approaches saw the same visual features.

**0.536** mean BLEU-1 across three runs, versus 0.430 for retrieval.

My earlier two-person project used a CNN and an LSTM. For this fresh image-only benchmark I used frozen ResNet-18 features, a 2,277-token vocabulary and a 192-unit LSTM. One byte-identical training duplicate was removed.

The training set contained 5,999 images and 29,995 captions. I selected the primary checkpoint at epoch 9 by validation loss on 1,000 images. Greedy decoding on 1,000 separate test images used five reference captions per image. Two additional runs used the same selection rule. Their BLEU-1 scores were 0.560 and 0.553, compared with 0.494 on the first run.

## Interpretation

BLEU measures word overlap. It cannot establish factual accuracy. A paired bootstrap over 2,000 resamples put the first run’s BLEU-1 improvement between 4.87 and 7.70 points. The original project’s historical score used an undocumented protocol.

## Reproduction

Run from the project directory in a fresh Python 3.13 environment. Install dependencies with `python -m pip install -r requirements.txt`. Keep existing outputs in a separate copy before rerunning.

This image-only reconstruction uses the [Flickr8k mirror](https://huggingface.co/datasets/jxie/flickr8k) pinned in features.py. Check applicable terms before downloading. It fetches roughly 1.1 GB and torchvision weights. The original app, photos, caption files and checkpoints are excluded.

    python features.py private/images
    python caption.py private/images
    python uncertainty.py private/images
    python caption.py private/images/decoder.pt path/to/a/photo.jpg

Training uses cross-entropy with padding excluded, a vocabulary threshold of six, and up to 10 epochs. Each image has five references. Evaluation uses lowercase word tokens, greedy decoding up to 24 tokens and unsmoothed corpus BLEU via NLTK. The retrieval baseline selects the first caption of the most similar training image by cosine similarity. The shuffled control rotates image features by one row. Inference times exclude image embedding and compare batches of 1,000 cached examples.

The primary run uses seed 451. For seeds 452 and 453 run main(Path('private/images'),seed) from caption.py in separate working directories with their own feature copies. Each writes metrics.json and a local decoder. replicates.json contains all three outputs. The 2,000 paired resamples in uncertainty.json refer to seed 451. All three runs improved overlap but decoding took longer than retrieval. The test is offline, with no guarantee for new domains or video.
