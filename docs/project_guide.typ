// Anomaly-Guided Defect Classification — Technical Project Guide

#set document(
  title: "Anomaly-Guided Defect Classification: Technical Project Guide",
  author: "2110433 Computer Vision",
)

#set page(
  paper: "a4",
  margin: (x: 2.0cm, y: 2.0cm),
  numbering: "1",
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: luma(110), style: "italic")
      Anomaly-Guided Defect Classification — Technical Project Guide
      #h(1fr)
      2110433 Computer Vision
      #v(-0.5em)
      #line(length: 100%, stroke: 0.4pt + luma(185))
    ]
  },
  footer: context {
    set align(center)
    set text(size: 9pt, fill: luma(90))
    counter(page).display()
  },
)

#set text(font: "New Computer Modern", size: 10pt, lang: "en")
#show raw: set text(font: "Latin Modern Mono", size: 8.6pt)

#set par(justify: true, leading: 0.6em, spacing: 0.85em)
#set heading(numbering: "1.1.")
#show heading.where(level: 1): it => {
  v(0.95em, weak: true)
  set text(size: 11.8pt, weight: "bold")
  it
  v(0.35em, weak: true)
}
#show heading.where(level: 2): it => {
  v(0.7em, weak: true)
  set text(size: 10.4pt, weight: "bold")
  it
  v(0.25em, weak: true)
}

#show figure.caption: it => {
  set text(size: 8.7pt, fill: black)
  block(width: 96%, align(left, it))
}

#let ieeetable(columns: auto, align: left, header: (), ..rows) = {
  set text(size: 8.6pt, hyphenate: false)
  set par(justify: false, leading: 0.5em)
  table(
    columns: columns,
    align: align,
    stroke: (_, y) => (
      top: if y == 0 { 1pt + black } else if y == 1 { 0.6pt + black } else { none },
      bottom: 0.4pt + luma(220),
    ),
    inset: (x: 5pt, y: 4.5pt),
    table.header(..header.map(h => strong(h))),
    ..rows
  )
}

// =============================================================================
// Title, Abstract, and Table of Contents
// =============================================================================
#align(center)[
  #text(size: 14.5pt, weight: "bold")[
    Anomaly-Guided Defect Classification: Technical Project Guide
  ]
  #v(0.35em)
  #text(size: 9.5pt, fill: luma(80))[
    2110433 Computer Vision, Chulalongkorn University #h(0.6em) $dot.c$ #h(0.6em)
    Baseline: PatchCore with WideResNet-50
  ]
]

#v(0.55em)
#align(center)[
  #block(
    width: 95%,
    stroke: (y: 0.6pt + luma(165)),
    inset: (y: 7pt, x: 4pt),
  )[
    #align(center)[#text(size: 9.5pt, weight: "bold")[Abstract]]
    #v(0.2em)
    #set text(size: 9.2pt)
    This guide reports our extension of PatchCore and evaluates whether its
    localization improves few-shot defect classification. Starting from the original
    WideResNet-50 CNN baseline, we introduce a spatial compatibility adapter that
    enables three Vision Transformer backbones—DINOv2, ViT-Base, and Swin-Base—to
    plug directly into PatchCore without altering downstream scoring. On the MVTec
    AD pill benchmark, DINOv2 achieves the highest pixel localization at 98.46%
    full-pixel AUROC while fitting 6.6 times faster than WideResNet-50 on CPU,
    whereas WideResNet-50 retains the highest image-level AUROC at 97.05%. In
    three-shot CLIP classification, combining the full image with the PatchCore crop
    increases macro recall from 38.10% to 42.70%. A local browser demo combines
    PatchCore with a five-shot CLIP classifier to inspect camera frames.
  ]
]

#v(0.35em)
#outline(title: [Contents], indent: 1.2em, depth: 2)

// =============================================================================
// Section 1: PatchCore and Transformer Backbones
// =============================================================================
= PatchCore and Transformer Backbones

== PatchCore Overview

PatchCore detects visual anomalies without gradient-based training. Rather than
updating network weights, it extracts mid-level patch descriptors from defect-free
training images, compresses them into a compact memory bank, and scores test patches
by their nearest-neighbor distance to normal appearance. @fig-baseline illustrates
the baseline WideResNet-50 pipeline with concrete tensor dimensions for one
$3 times 224 times 224$ input image and 267 normal training images from MVTec AD pill.

- *Mid-level extraction:* Forward hooks read Layer 2 ($512 times 28 times 28$) and
  Layer 3 ($1024 times 14 times 14$) from a frozen WideResNet-50 and stop early,
  preserving local texture while avoiding ImageNet classification bias.
- *Patch construction and coreset bank:* Each map is unfolded into $3 times 3$
  local neighborhoods, aligned to the $28 times 28$ grid, and pooled into 784 patch
  vectors of dimension $D = 1024$. Across 267 training images, $267 times 784 =$
  209,328 patches are compressed by 10% greedy coreset sampling into a
  20,932 $times$ 1024 FAISS index.
- *Patch grid and final outputs:* At test time, exact $L_2$ nearest-neighbor search
  assigns one distance per patch, forming a $28 times 28$ patch score grid. Taking
  the maximum value yields the scalar image anomaly score, while bilinear upsampling
  and Gaussian smoothing convert the grid into a $224 times 224$ pixel heatmap.

#figure(
  image("diagrams/pipeline_baseline.png", width: 100%),
  caption: [Baseline PatchCore architecture with WideResNet-50 showing concrete
  dimensions per image ($3 times 224 times 224$) and across 267 MVTec pill training
  images. The dashed blocks show the Stage 2 and camera workflows as originally proposed.],
) <fig-baseline>

== Replacing WideResNet-50 with Vision Transformers

Swapping WideResNet-50 for Vision Transformers fails in original PatchCore for two
structural reasons: plain ViTs such as DINOv2 and ViT-Base emit 3D token sequences
with a leading class token rather than 4D spatial maps, and hierarchical Swin stages
emit channel-last 4D maps ($H times W times C$) rather than channel-first maps
($C times H times W$). In addition, DINOv2 defaults to $518 times 518$ inputs and
requires dynamic positional embedding interpolation to accept $224 times 224$ images.

@fig-swap shows the single compatibility adapter inserted directly after backbone
feature extraction so all three Transformers reuse the identical downstream PatchCore
tail from @fig-baseline. For DINOv2 and ViT-Base, the adapter strips the leading
class token and reshapes the remaining patch tokens into a square 4D grid
($16 times 16$ for DINOv2, $14 times 14$ for ViT-Base). For Swin-Base, it permutes
the axes of Stages 1 and 2 from NHWC to NCHW, keeping the same $28 times 28$ final
patch grid as WideResNet-50. Each backbone's channel width directly sets its patch
embedding dimension $D$ and resulting 10% memory-bank size.

#figure(
  image("diagrams/backbone_swap.png", width: 100%),
  caption: [Backbone replacement and compatibility adapter for DINOv2, ViT-Base, and
  Swin-Base (per $3 times 224 times 224$ image; 10% bank sizes over 267 training
  images). Every branch converts incompatible Transformer outputs into standard 4D
  NCHW tensors before entering the shared PatchCore tail of @fig-baseline.],
) <fig-swap>

// =============================================================================
// Section 2: Evaluation on MVTec Pill
// =============================================================================
= Evaluation on MVTec Pill

We evaluate all four backbones on the MVTec AD pill category (267 defect-free
training images and 167 test images spanning seven defect types) at $224 times 224$
resolution with 10% coreset sampling and $k = 1$ nearest neighbor on CPU. Pill
consists of speckled Fisherman's Friend lozenges targeted by the camera demo and
has the lowest published WideResNet-50 image AUROC among all 15 MVTec categories
at 96.67%.

#figure(
  ieeetable(
    columns: (1.55fr, 0.72fr, 0.72fr, 0.78fr, 0.95fr, 0.85fr),
    align: (left, right, right, right, right, right),
    header: ([Backbone ($224 times 224$)], [Image AUROC], [Full Pixel], [Anom.\ Pixel], [Memory Bank], [Fit / Test (s)]),
    [Paper WideResNet-50], [0.9667], [0.9780], [0.9760], [20,932 $times$ 1024], [---],
    [WideResNet-50], [*0.9705*], [0.9782], [0.9762], [20,932 $times$ 1024], [161.3 / 50.1],
    [DINOv2 (ViT-S/14)], [0.9534], [*0.9846*], [*0.9820*], [*6,835 $times$ 384*], [*24.4 / 10.4*],
    [ViT-Base (ViT-B/16)], [0.8088], [0.9499], [0.9432], [5,233 $times$ 768], [35.9 / 18.9],
    [Swin-Base], [0.9198], [0.9787], [0.9760], [20,932 $times$ 512], [171.2 / 38.4],
  ),
  caption: [Test-set results on MVTec AD pill (167 test images, CPU). Bold marks the
  best value per column among local runs. Our WideResNet-50 run reproduces the
  published PatchCore baseline.],
) <tab-eval>

Our local WideResNet-50 run reproduces the published baseline closely (97.05% vs.
96.67% image AUROC; 97.82% vs. 97.80% pixel AUROC). Among Transformers, self-supervised
DINOv2 delivers the strongest pixel localization at 98.46% full-pixel and 98.20%
anomaly-pixel AUROC while cutting CPU fit time by 6.6 times and memory-bank footprint
by roughly 8 times due to its compact $16 times 16$ grid and 384-dimensional
embeddings. Swin-Base preserves the $28 times 28$ grid and edges out WideResNet-50
on full-pixel AUROC (97.87%), though with lower image AUROC (91.98%). Supervised
ViT-Base performs weakest (80.88% image AUROC), reflecting both its coarse
$14 times 14$ patch grid and classification-biased features near Block 11. @fig-qual
confirms these trends qualitatively on a contamination defect: WideResNet-50,
DINOv2, and Swin-Base isolate the defect sharply, whereas ViT-Base spreads high
anomaly responses across the normal tablet surface.

#figure(
  [
    #image("diagrams/qualitative_pill.png", width: 100%)
    #v(-0.45em)
    #set text(size: 8.2pt)
    #grid(
      columns: (1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
      align: center,
      [(a) Input], [(b) Ground Truth], [(c) WideResNet-50],
      [(d) DINOv2], [(e) ViT-Base], [(f) Swin-Base],
    )
  ],
  caption: [Qualitative localization on an MVTec pill contamination sample. DINOv2
  and Swin-Base produce clean, concentrated activations matching the ground-truth
  mask, while supervised ViT-Base exhibits diffuse false activations.],
) <fig-qual>

// =============================================================================
// Section 3: Defect Classification with CLIP
// =============================================================================
= Defect Classification with CLIP

== Setup and zero-shot baseline

Stage 2 assigns one of seven defect types to an image. PatchCore with DINOv2
provides a heatmap, which we threshold at 60% of its per-image range. We enclose
the selected pixels in a bounding box, map it to the original image coordinates,
and expand it by 15% of the box width or height on each side.

As an initial baseline, frozen CLIP ViT-B/32 ranked one text prompt per class on
all 141 defective MVTec AD pill images. Top-1 accuracy was 13.48% for the full
image, 15.60% for the PatchCore crop, and 12.06% for a crop from the ground-truth
mask. These results motivated using labeled image examples.

== Three-shot comparison

We drew three labeled support images per defect class and evaluated the
remaining 120 images. Across 100 seeded splits, all methods shared the same
support and query images within each split. For each view, we averaged the
normalized CLIP embeddings of the support images in each class and normalized
the result to form a class prototype. The two-view methods gave equal weight to
the full-image and crop cosine scores before selecting the highest-scoring class.
The center crop used the same width and height as the corresponding PatchCore
crop, with its location fixed at the image center.

#figure(
  ieeetable(
    columns: (2.3fr, 0.8fr, 0.9fr),
    align: (left, right, right),
    header: ([CLIP input], [Top-1 accuracy], [Macro recall]),
    [Full image], [34.56%], [38.10%],
    [Full image + size-matched center crop], [29.02%], [36.33%],
    [*Full image + PatchCore crop*], [*36.95%*], [*42.70%*],
  ),
  caption: [Mean classification scores across 100 paired three-shot splits.
  Macro recall, the primary metric, weights all seven defect classes equally.],
) <tab-clip-3shot>

#figure(
  ieeetable(
    columns: (1.85fr, 1fr, 1fr),
    align: (left, right, right),
    header: ([Baseline], [Macro recall gain], [95% bootstrap CI]),
    [Full image], [*+4.60 pp*], [+1.22 to +8.00 pp],
    [Full image + size-matched center crop], [*+6.36 pp*], [+4.14 to +8.61 pp],
  ),
  caption: [Macro recall gains for full image + PatchCore crop. Differences use
  unrounded scores. We generated 10,000 paired bootstrap samples by resampling
  original images within each class, keeping all query appearances of each image
  together across splits.],
) <tab-clip-effects>

Both 95% intervals in @tab-clip-effects lie above zero, indicating statistically
significant gains in macro recall at the nominal 95% confidence level for this
evaluation. The comparison with the size-matched center crop supports the value
of the location selected by PatchCore. Top-1 accuracy also increased by 2.39
percentage points over full-image input and by 7.93 points over the center-crop
combination. The splits reuse the same collection of pill images, so validation
on a new image collection is needed to establish how well the gains generalize.

#figure(
  image("diagrams/clip_3shot_confusion.svg", width: 100%),
  caption: [Row-normalized confusion matrices for the three methods in
  @tab-clip-3shot. Each panel pools 12,000 query predictions across the 100 shared
  splits. Entries show percentages within each true class, rounded to whole
  numbers. Contam. denotes contamination, and imprint denotes faulty imprint.],
) <fig-clip-confusion>

Compared with full-image input, PatchCore fusion raises recall for pill type
from 71.00% to 95.33% and for contamination from 22.22% to 40.11%.
Recall for combined defects falls from 32.57% to 23.21%.

== Five-shot classifier for the demo

We evaluated a separate classifier for the web demo using the same frozen CLIP
ViT-B/32 encoder. The two-view SVMs concatenate the normalized full-image and
PatchCore-crop embeddings with equal weight. The selected classifier uses a
radial basis function (RBF) kernel with $C = 4$ and scale-based gamma.

Across 100 seeded splits, we reserved five labeled images per class (35 total)
and evaluated the same remaining 106 defective images for all methods within
each split. The three-shot reference used the first three of those five support
images per class.

#figure(
  ieeetable(
    columns: (1.2fr, 1.8fr, 0.75fr, 0.8fr),
    align: (left, left, right, right),
    header: ([Classifier], [CLIP input], [Top-1 accuracy], [Macro recall]),
    [3-shot prototype], [Full image + PatchCore crop], [36.66%], [42.71%],
    [5-shot prototype], [Full image + PatchCore crop], [39.40%], [46.09%],
    [5-shot linear SVM], [Full image], [35.57%], [38.88%],
    [5-shot linear SVM], [Full image + PatchCore crop], [36.06%], [43.24%],
    [5-shot RBF SVM], [Full image], [37.50%], [44.17%],
    [*5-shot RBF SVM*], [*Full image + PatchCore crop*], [*42.29%*], [*48.61%*],
  ),
  caption: [Mean still-image classification results across 100 splits with
  matched queries. The strongest variant was selected for the demo.],
) <tab-demo-classifier>

With the five-shot RBF SVM held fixed, adding the PatchCore crop increased
top-1 accuracy by 4.79 percentage points and macro recall by 4.44 points. The
two-view version had higher top-1 accuracy in 77 of 100 splits.

// =============================================================================
// Section 4: Live Camera Demo
// =============================================================================
#pagebreak(weak: true)
= Live Camera Inspection Demo

== Local workflow

The web app runs at #link("http://127.0.0.1:8000")[127.0.0.1:8000]. The browser
requests camera access and sends the center square of a video frame to the local
Python server as a PNG. The operator can inspect a single frame or enable
automatic inspection, which waits for the current result before scheduling the
next frame.

PatchCore with DINOv2 produces a heatmap overlay and compares the image anomaly
score with the threshold shown in the browser. A score above the threshold
yields a defect decision. When a valid region is available, CLIP encodes the full
frame and the crop, and the five-shot RBF SVM predicts a defect type. The page
shows the heatmap, decision, score, threshold, and available crop and class.
Frame processing stays on the local computer.

== Verification and limits

We verified the browser workflow in Chrome with a simulated camera, including
manual capture, automatic inspection, and heatmap display. The local inference
endpoint also correctly returned a good decision for a normal MVTec image and
a scratch label for a scratched MVTec image submitted as PNG. Classification
scores in @tab-demo-classifier come from labeled defective still images.
Detection and classification accuracy on physical webcam footage remain
unmeasured.

The initial threshold is 7.372, the maximum score among 13 normal MVTec
calibration images. The page allows the operator to adjust it. A physical
evaluation should calibrate on normal samples captured with fixed lighting
and a matte dark background, then measure performance on separate samples
captured under the same conditions.
