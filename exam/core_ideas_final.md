# 고급표현학습 기말 대비 — Core Ideas (L08–)

> 기말 치트시트야. **L08부터** 강의가 끝날 때마다 블록을 이어 붙여.
> 기말 일정은 2026-12-10 (W15)이고, 범위는 W10–W14 = L08–L12야. **비누적으로 확정됐어** (교수님 12/3: "중간 이후부터 오늘까지"). 중간 치트시트 `exam/core_ideas.md`는 L08–L12에 나오는 배경(pseudo label, confirmation bias, contrastive 등)을 다시 볼 때만 참고해.
> 이 파일은 `exam/_parts/NN_*.md`의 A·B 섹션을 그대로 모은 거야. 고칠 땐 pool 파일을 고치고 `python3 -I exam/_tools/make_core_final.py`로 다시 생성해.
> 각 방법은 **Problem → Core idea → vs. previous** 순서고, 뒤집기 함정은 `Definition ↔ trap` 줄에 있어. 문제는 pool의 C·D, 부품 역할은 E, pipeline은 F, 코드 카드는 `exam/pseudocode_final.md`에 있어.

## 목차

- [08. Weakly-Supervised Learning I](#08)
- [09. Weakly-Supervised Learning II](#09)
- [10. Active Learning I](#10)
- [11. Active Learning II](#11)
- [12. Masked Autoencoders](#12)

---

<a id="08"></a>

## 08. Weakly-Supervised Learning I

### Core ideas

#### Weak supervision (Bearman et al., ECCV 2016 ← slide엔 "Berman et al.", p.3–4, 8)
- **Problem**: Detailed annotation is slow and expensive. Annotation time grows from image-level class labels to points, boxes, and pixel labels.
- **Core idea**: Train with "Lower degree (or cheaper) annotation at train time than the required output at test time". It "Typically uses pretrained networks and fine-tunes them by using weak supervision".
- **vs. previous / key difference**: Regular supervision gives annotation at the level of the output (a box to predict boxes). Weak supervision asks the model to output more than the labels contain, such as boxes from image labels.
- **Keywords**: lower degree (or cheaper) annotation, train time vs test time, image label, point, bounding box, pixel labels, annotation time, pretrained network, fine-tune
- **Definition ↔ trap**: "Weak supervision uses cheaper annotation at train time than the output required at test time." ↔ "Weak supervision uses cheaper annotation at test time than the output required at train time."
- 한 줄: train 때 주는 label이 test 때 내야 할 출력보다 약하고 싸.

#### Related settings: semi-supervised, transfer, self-supervised (Jeong et al., NeurIPS 2019; Hoffman NIPS 14, p.5–7)
- **Problem**: Several settings reduce annotation, and their names are easy to confuse. They differ in which labels each image has.
- **Core idea**: **Semi-supervised**: labeled (bounding box) + unlabeled images. **Weakly semi-supervised**: labeled (bounding box) + weakly labeled (image label) images. **Transfer learning**: learn detectors for auxiliary categories with bounding boxes, then transfer the knowledge to weakly supervised categories. **Self-supervised learning**: define a pretext task, learn representations in an unsupervised way, then transfer pre-trained weights to a downstream task.
- **vs. previous / key difference**: In plain weakly supervised learning every image has only an image label. Semi-supervised images may have no label at all, and weakly semi-supervised images have either a box or an image label. Self-supervised transfer still "requires regular annotations" downstream.
- **Keywords**: labeled, unlabeled, weakly labeled, auxiliary categories, pretext task, downstream task
- **Definition ↔ trap**: "Weakly semi-supervised learning uses box-labeled images and image-labeled images." ↔ "Weakly semi-supervised learning uses box-labeled images and unlabeled images."
- 한 줄: 나머지 이미지에 image label이 있으면 weakly semi, 아무 label도 없으면 semi야.

#### Challenges: generic recognition and co-occurrence (p.9–13, 40)
- **Problem**: Object recognition already faces intra-class variations (appearance, viewpoint, scale, aspect ratio), background clutter, and occlusions. An image label adds a further ambiguity about what the object is.
- **Core idea**: Things that occur together cannot be separated by an image label alone. There are three cases: **parts vs object** (face vs person), **context vs object** (rail vs train), and **multiple vs single instance** (several sheep vs one sheep). So "WSOD is an ill-posed problem and ambiguous due to part/whole and co-occurence issues" (slide spelling).
- **vs. previous / key difference**: Box labels state the object's extent directly. An image label only says the class is present somewhere, so the model must infer the extent.
- **Keywords**: intra-class variations, background clutter, occlusions, cooccurrence, parts vs object, context vs object, multiple vs single instance, ill-posed
- **Definition ↔ trap**: "An image label cannot tell a train from the rail that always appears with it." ↔ "An image label is enough to separate a train from its rail."
- 한 줄: 늘 같이 나오는 건 image label만으론 못 갈라 (part, context, 여러 instance).

#### Multiple-Instance Learning, MIL (p.15)
- **Problem**: We know whether a class is in an image, but not which window contains it.
- **Core idea**: "MIL reformulates weakly supervised object detection as a bag classification problem, where each image is a bag of candidate windows, and only the bag label (not the instance labels) is known." The goals are to find true positive instances and to train a window classifier.
- **vs. previous / key difference**: Supervised detection labels each window. MIL labels only the bag, so instance labels are unknown (interpretation: hidden variables).
- **Keywords**: bag, instance, bags = images, instances = windows, positive bags, negative bags, bag label, window classifier
- **Definition ↔ trap**: "In MIL, each image is a bag of windows and only the bag label is known." ↔ "In MIL, each image is a bag of windows and the instance labels are known."
- 한 줄: 사진 = bag, window = instance. bag label만 알아.

#### Standard MIL pipeline (p.16, 19, 32)
- **Problem**: A detector is needed to find the windows, and the windows are needed to train the detector.
- **Core idea**: After initialization, use "Two step alternating optimization": **Re-train** the detector on the selected windows, then **Re-localize** the windows with that detector, and repeat.
- **vs. previous / key difference**: Instead of solving both unknowns at once, fix one and update the other. The cost is two challenges: "Sensitive to initialization (local minimum)" and "Overfitting (locking) to predicted windows".
- **Keywords**: initialize, re-train, re-localize, alternating optimization, local minimum, locking
- **Definition ↔ trap**: "Re-train fixes the windows and updates the detector; re-localize fixes the detector and updates the windows." ↔ "Re-train fixes the detector and updates the windows; re-localize fixes the windows and updates the detector."
- 한 줄: box 고정하고 detector 학습, detector 고정하고 box 다시 고르기를 반복.

#### Bag generation (p.17)
- **Problem**: A bag needs candidate windows.
- **Core idea**: **Sliding windows** are dense over translations, scales, and aspect-ratios (a 4D space). **Object proposals** (Selective Search, Edge Boxes) give about 2k windows per image and are "Commonly used in WSOD".
- **vs. previous / key difference**: Sliding windows scan the image exhaustively. Proposals only keep regions that may hold an object.
- **Keywords**: sliding windows, 4D space, object proposals, Selective Search, Edge Boxes, ~2k per image
- **Definition ↔ trap**: "Object proposals are commonly used to build bags in WSOD." ↔ "Sliding windows are commonly used to build bags in WSOD."
- 한 줄: bag은 보통 object proposal 약 2k개로 만들어.

#### Initialization (Song et al., ICML 2014, p.18)
- **Problem**: The pipeline is sensitive to initialization, so the starting boxes matter.
- **Core idea**: Simple strategies use the whole image or the whole image minus a margin. Song et al. build a graph across positive images and pick initial boxes that are (1) **relevant** (occur in many positive images), (2) **discriminative** (dissimilar to the boxes in the negative images), and (3) **complementary** (capture multiple modes).
- **vs. previous / key difference**: The whole-image start uses no data. The graph start uses agreement among positives and contrast with negatives.
- **Keywords**: whole image, margin, proposal graph, relevant, discriminative, complementary
- **Definition ↔ trap**: "Song's initial boxes are dissimilar to boxes in negative images." ↔ "Song's initial boxes are similar to boxes in negative images."
- 한 줄: 시작 box는 positive에 자주 나오고, negative와 다르고, 여러 모양을 덮어야 해.

#### Re-localize and Re-train with hard max ([Nguyen ICCV 09, Bilen CVPR 14, Cinbis CVPR 14, Papadopoulos CVPR 16], p.20–21)
- **Problem**: How to turn a bag label into a window-level update.
- **Core idea**: **Re-localize**: $\arg\max_b A(x_b)$. "Pick the highest scoring window as positive", "Only one positive instance per image". **Re-train** ("Hinge and cross-entropy loss"): the hinge form requires $\max_b A(x_b) > \Delta$ for positive images and $\max_b A(x_b) < -\Delta$ for negative images. The cross-entropy form uses $\log(\mathrm{Softmax}(\max_b A(x_b)))$ for positive images and $\log(1-\mathrm{Softmax}(\max_b A(x_b)))$ for negative images.
- **vs. previous / key difference**: Unlike supervised detection (e.g. Faster-RCNN), "Only 1 positive instance is used in each positive image" and there are "No negative instances from positive image". All proposals in negative images are treated as negatives.
- **Keywords**: argmax, proposal, appearance model, features, margin Δ, hinge, cross-entropy
- **Definition ↔ trap**: "The standard max formulation keeps one positive instance per image." ↔ "The standard max formulation keeps every window above the margin as positive."
- 한 줄: 제일 높은 window 하나만 positive, negative 사진은 window 전부 negative.

#### Relaxing the max operator (Bilen et al., BMVC 2014, p.22)
- **Problem**: A hard max commits to one proposal, so a wrong early pick is learned as truth.
- **Core idea**: "Relax hard max into soft-max (log-sum-exp) to learn from multiple high-scoring proposals instead of a single proposal": $\log\sum_b \exp A(x_b^+) > \Delta$ and $\log\sum_b \exp A(x_b^-) < -\Delta$. "Hedge your bets on multiple proposals."
- **vs. previous / key difference**: Hard max uses one window. Log-sum-exp is "Less sensitive to initialization" and "Leverages multiple positive samples during training".
- **Keywords**: relaxing max, log-sum-exp, soft-max, hedge your bets, multiple positive samples
- **Definition ↔ trap**: "Log-sum-exp lets multiple high-scoring proposals contribute to training." ↔ "Log-sum-exp keeps only the single highest-scoring proposal."
- 한 줄: hard max를 log-sum-exp로 풀어서 여러 proposal에 걸어.

#### Self-paced learning (Sangineto et al., TPAMI 2019 ← slide엔 "PAMI 17", p.23)
- **Problem**: If an incorrect box is selected initially, the detector is trained on it, "leading to a vicious cycle (locking) where that same box is repeatedly selected".
- **Core idea**: Inspired by Curriculum Learning, train progressively, beginning with easy samples. Easiness measures: confidence of the max scoring window, allowing smaller windows, and intercategory competition.
- **vs. previous / key difference**: Conventional training uses all samples, including difficult ones, from the start. Self-paced training adds harder samples "as localization becomes more reliable".
- **Keywords**: curriculum learning, easy samples, locking, vicious cycle, easiness measures
- **Definition ↔ trap**: "Self-paced WSOD starts from easy images and adds harder ones later." ↔ "Self-paced WSOD starts from all images and removes the easy ones later."
- 한 줄: 쉬운 샘플부터 학습해서 locking을 줄여.

#### Multifold MIL (Cinbis et al., TPAMI 2017 ← slide image credit은 "Sangineto PAMI 17", p.24)
- **Problem**: "Detector overfits into the given proposal", so re-localization returns the same window it was trained on.
- **Core idea**: "the detector performing localization for an image must be one that has not been trained on that image." "Train using positive examples in all folds but k, and all negative examples", then re-localize fold k with that detector.
- **vs. previous / key difference**: Standard MIL localizes an image with a detector that was trained on that image. Multifold MIL uses cross-validation style training, so the localizer has never seen the image.
- **Keywords**: folds, all folds but k, all negative examples, cross-validation style, overfitting
- **Definition ↔ trap**: "Each image is localized by a detector that has never seen that image." ↔ "Each image is localized by the detector that was trained on that image."
- 한 줄: 내 box는 나를 안 본 detector가 골라 줘.

#### Pairwise similarity, sub-categories, exemplars ([Chum CVPR 07, Deselaers ECCV 10, Siva ICCV 11, Bilen CVPR 15], Wang et al., ECCV 2014, p.25–26)
- **Problem**: Each image is localized on its own, so selected windows may disagree across positive images.
- **Core idea**: **Pairwise similarity**: "Enforce consistency across positive images by jointly selecting similar object proposals". In the fully connected CRF, nodes are images, states are windows, the unary term is objectness scores, and the pairwise term is similarity between windows. **Sub-categories**: cluster via pLSA to model intra-class variation. **Exemplars**: pick representative samples.
- **vs. previous / key difference**: Pairwise similarity gives "Less overfitting" but is "Expensive to optimize" (N² similarities) and "Ignores intra-class variation". Sub-categories model that variation but are "Sensitive to number of clusters". Exemplars have "No need to set number of clusters".
- **Keywords**: fully connected CRF, N² similarities, intra-class variation, pLSA, sub-categories, exemplars, number of clusters
- **Definition ↔ trap**: "Exemplars do not need the number of clusters to be set." ↔ "Exemplars are sensitive to the number of clusters."
- 한 줄: 사진끼리 비슷한 box를 같이 고르되, 다양성은 sub-category나 exemplar로 살려.

#### Additional cue: context (Russakovsky ECCV 12, Kantorov et al., ECCV 2016, p.27)
- **Problem**: Object appearance alone may pick parts or background.
- **Core idea**: "Background provides contextual cues for recognition". **Additive**: "select a ROI that is semantically compatible with its context". **Contrastive**: "select a ROI that is outstanding from its context".
- **vs. previous / key difference**: Earlier scores look only inside the window. Context compares the window with its surroundings, which gives "Better separation of foreground and background".
- **Keywords**: context, ROI, foreground, background, additive, contrastive
- **Definition ↔ trap**: "The contrastive model selects a ROI that stands out from its context." ↔ "The contrastive model selects a ROI that is semantically compatible with its context."
- 한 줄: additive는 주변과 어울리는 ROI, contrastive는 주변에서 튀는 ROI.

#### Additional cue: objectness (Slide credit: Vittorio Ferrari, p.28)
- **Problem**: Re-localization can drift to background or to discriminative parts.
- **Core idea**: Objectness quantifies "how likely a window is to contain an object of any class". Selection becomes $\arg\max_b \lambda A(x_b) + (1-\lambda)\mathrm{Obj}(b)$. It "Steers re-localization towards objects and away from background" and "Pushes towards whole objects instead of sub-regions". Sources of Obj(b): EdgeBoxes, Selective Search, BING.
- **vs. previous / key difference**: The appearance model $A$ is class-specific. Objectness is "a class-independent prior".
- **Keywords**: objectness, any class, class-independent prior, λ, Obj(b), whole objects, sub-regions
- **Definition ↔ trap**: "Objectness scores a window for an object of any class." ↔ "Objectness scores a window for the target class only."
- 한 줄: class 상관없이 물체다운 window에 점수를 더해.

#### Priors: equivariance (Bilen et al., BMVC 2014, p.29)
- **Problem**: Predictions for an image and its transformed copy may disagree.
- **Core idea**: "The predicted output should be equivariant to image transformations." If the image changes, the prediction changes in the same way. The figure shows score maps of an image and its mirrored copy before and after.
- **vs. previous / key difference**: (interpretation) Invariance keeps the output the same. Equivariance moves the output along with the input, which fits locations.
- **Keywords**: prior, equivariant, image transformations
- **Definition ↔ trap**: "The predicted output should be equivariant to image transformations." ↔ "The predicted output should stay unchanged when the object moves in the image."
- 한 줄: 사진을 뒤집으면 예측 위치도 같이 뒤집혀야 해.

#### Priors: scale (Shi & Ferrari, ECCV 2016, p.30)
- **Problem**: Weak detectors make localization errors caused by object parts.
- **Core idea**: Add an object-size prior. "Curriculum learning (bigger objects down to smaller ones)" and "Weight object proposals according to estimated size".
- **vs. previous / key difference**: It "Requires training a size estimator from a small set", so (interpretation) it needs a little extra supervision.
- **Keywords**: curriculum learning, bigger to smaller, size estimator, size order, size weighting
- **Definition ↔ trap**: "The scale prior learns from bigger objects down to smaller ones." ↔ "The scale prior learns from smaller objects up to bigger ones."
- 한 줄: 큰 물체부터 배우고, proposal은 추정 크기로 가중해.

#### Priors: motion (Prest et al., CVPR 2012, p.31)
- **Problem**: A still image gives no temporal cue about where the object boundary is.
- **Core idea**: (1) Extract candidate spatio-temporal tubes based on motion segmentation, (2) select one tube per video jointly over all videos, (3) use objectness to reduce object candidates, (4) apply a domain adaptation method to address the video/image gap.
- **vs. previous / key difference**: "(+) Motion cues for object boundaries", "(-) Noisy data". Tubes transferred to image detectors give "much more reliable pseudo bounding boxes than using images alone".
- **Keywords**: spatio-temporal tubes, motion segmentation, one tube per video, domain adaptation, video/image gap
- **Definition ↔ trap**: "Motion selects one tube per video jointly over all videos." ↔ "Motion selects one tube per video independently of other videos."
- 한 줄: 영상의 움직임으로 tube를 뽑아 pseudo box를 만들고 image detector로 옮겨.

#### WSDDN: Weakly Supervised Deep Detection Network (Bilen & Vedaldi, CVPR 2016, p.34–35)
- **Problem**: "Previous work uses CNN as black-box feature extractor", so features are not trained for the weak task.
- **Core idea**: "First end-to-end WSOD method, finetunes a pre-trained deep network". It uses RoI-Pooling and a two stream architecture. **Classification**: "Associates each region with a class score". **Localization**: "Compares regions for each class". An element-wise product gives proposal scores, and a sum over proposals gives image scores (p.36 figure), so image labels can train it.
- **vs. previous / key difference**: (paper) It replaces the alternating re-train/re-localize loop with one network. Its limitations remain: it "Detects discriminative parts rather than whole object extent", "Groups multiple instances together", and compared with Faster RCNN it uses no multiple positive instances, no negative instances in positive images, and no bounding box regression.
- **Keywords**: end-to-end, RoI-Pooling, two stream, softmax over classes, softmax over proposals, element-wise product, sum over proposals, implicit instance scoring
- **Definition ↔ trap**: "The localization stream compares regions for each class." ↔ "The localization stream compares classes for each region."
- 한 줄: 두 softmax를 곱해 proposal 점수를 내고, 더해서 image label로 학습해.

#### OICR: Online Instance Classifier Refinement (Tang et al., CVPR 2017, p.36)
- **Problem**: "WSDDN learns to classify images based on implicit instance scoring", so nothing supervises instances directly.
- **Core idea**: "OICR learns to classify instances". It "Initially uses WSDDN to set instance labels" and "Iteratively refines them by using an instance classifier": WSDDN → pseudo labels → instance classifier → better pseudo labels → better instance classifier. The top proposal and surrounding ones become positives (p.37).
- **vs. previous / key difference**: WSDDN gets only image-level supervision. OICR adds instance-level pseudo labels, and each refinement head is supervised by the previous one inside one network. This is pseudo labeling at the instance level.
- **Keywords**: instance classifier, instance labels, pseudo labels, refinement, highest scoring proposal + surrounding ones, single pseudo object
- **Definition ↔ trap**: "OICR learns to classify instances." ↔ "OICR learns to classify images, while WSDDN learns to classify instances."
- 한 줄: WSDDN 점수로 pseudo instance label을 만들고, 다음 head가 그걸로 다듬어.

#### PCL: Proposal Cluster Learning (Tang et al., TPAMI 2020 ← slide엔 "PAMI 18", p.37)
- **Problem**: "There can be multiple positive instances in an image", but "OICR uses a single pseudo object per image".
- **Core idea**: PCL "builds an undirected graph of top- ranking proposals" and "iteratively selects vertices which have most connections to be the cluster centres". "It groups high-scoring proposals into clusters and uses each cluster as an independent pseudo object".
- **vs. previous / key difference**: OICR: one pseudo object from the top proposal and its neighbors. PCL: several pseudo objects, one per cluster, "leading to more accurate instance-level supervision". The p.37 figure also assigns label 0 to a cluster inside a positive image.
- **Keywords**: proposal cluster, undirected graph, top-ranking proposals, cluster centres, independent pseudo object, multiple positive instances
- **Definition ↔ trap**: "PCL uses each cluster as an independent pseudo object." ↔ "PCL uses a single pseudo object per image."
- 한 줄: 높은 proposal을 cluster로 묶어서 cluster마다 pseudo object 하나.

#### Instance-Aware, Context-Focused, and Memory-Efficient WSOD (Ren et al., CVPR 2020, p.38–39)
- **Problem**: OICR and PCL "mainly improve pseudo-label quality". The detector still focuses on the most salient parts.
- **Core idea**: "Builds on WSDDN and OICR". It "Picks top p % of the highest scoring proposals and surrounding ones as positives" and "Introduces ConcreteDropBlock: a data-driven and parametric drop-out to drop the most relevant regions", trained by "Adversarial optimization": $w^*,\theta^* = \arg\min_w\max_\theta \sum_I \mathcal{L}_{\text{img}}(w,\theta)+\mathcal{L}_{\text{roi}}(w,\theta)$. (paper) $w$ = detector parameters, $\theta$ = Concrete DropBlock parameters.
- **vs. previous / key difference**: "this work explicitly addresses the discriminative-part problem". Hiding the most discriminative regions forces the detector "to attend to the entire object". The p.38 figure also has a regression head (paper: its target comes from pseudo boxes).
- **Keywords**: top p %, ConcreteDropBlock, adversarial optimization, min-max, discriminative parts, student, MIST (paper: Multiple Instance Self-Training), regression
- **Definition ↔ trap**: "ConcreteDropBlock drops the most relevant regions." ↔ "ConcreteDropBlock drops the least relevant regions."
- 한 줄: 제일 눈에 띄는 부분을 적대적으로 가려서 물체 전체를 보게 해.

### Must-know definitions & distinctions
- **Weak supervision**: "Lower degree (or cheaper) annotation at train time than the required output at test time" (p.4).
- **WSOD**: object detection trained with image-level labels only, with boxes as the output at test time (p.4–5, 14).
- **Semi-supervised vs weakly semi-supervised**: box-labeled + **unlabeled** images vs box-labeled + **image-labeled** images (p.5).
- **Bag vs instance**: bag = image, instance = window. Only the **bag** label is known (p.15).
- **Positive bag vs negative bag**: an image that contains the class vs one that does not. All proposals in negative images are treated as negatives (p.15, 21).
- **Re-train vs re-localize**: update the detector with the windows fixed vs update the windows with the detector fixed (p.16, 20–21).
- **Locking**: the detector overfits to predicted windows, so "that same box is repeatedly selected" (p.16, 23).
- **Sliding windows vs object proposals**: dense scan over a 4D space vs Selective Search or Edge Boxes, about 2k per image, "Commonly used in WSOD" (p.17).
- **Appearance model $A(x_b)$**: the score of proposal $b$ computed from its features $x_b$ (p.20).
- **Hard max vs log-sum-exp**: one window receives the update vs several high-scoring windows share it (p.20–22).
- **Margin Δ**: the score gap required, above Δ for positive images and below −Δ for negative images (p.21–22).
- **Self-paced learning**: train progressively, beginning with easy samples (p.23).
- **Multifold MIL**: positives in all folds but k plus **all** negatives; re-localize fold k with that detector (p.24).
- **Pairwise similarity**: jointly selects similar windows across positive images; costs N² similarities and ignores intra-class variation (p.25).
- **Sub-categories vs exemplars**: pLSA clusters (sensitive to the number of clusters) vs representative samples (no need to set it) (p.26).
- **Additive vs contrastive context**: ROI semantically **compatible** with its context vs ROI **outstanding** from its context (p.27).
- **Objectness**: how likely a window is to contain an object of **any** class; a class-independent prior (p.28).
- **Equivariance**: the output should change along with the image transformation (p.29).
- **Scale prior**: curriculum from **bigger** objects down to smaller ones; needs a size estimator trained on a small set (p.30).
- **Spatio-temporal tube**: a candidate object region followed through video frames, from motion segmentation (p.31).
- **Classification stream vs localization stream (WSDDN)**: gives each region a class score (softmax over classes) vs compares regions for each class (softmax over proposals) (p.34, 36).
- **Discriminative part**: the most salient part of an object, such as a face, which a weak detector picks instead of the whole object (p.35, 38).
- **OICR vs WSDDN**: learns to classify **instances** vs classifies images through implicit instance scoring (p.36).
- **OICR vs PCL**: a single pseudo object (top proposal + surrounding ones) vs one pseudo object per proposal cluster (p.37).
- **ConcreteDropBlock**: "a data-driven and parametric drop-out to drop the most relevant regions" (p.38).

---

<a id="09"></a>

## 09. Weakly-Supervised Learning II

### Core ideas

#### Fully vs weakly supervised semantic segmentation (Slide credit: Rodrigo Benenson, p.3–4, 19)
- **Problem**: Semantic segmentation needs a class for every pixel. Pixel masks for training are the most expensive kind of label.
- **Core idea**: "Fully supervised → **Directly** supervised": the training label is the pixel mask itself. "Weakly supervised → **Indirectly** supervised": the training label is weaker than the output, e.g. a few clicked points in the p.4 figure. The lecture's main setting is "Image-level labels at training time" → "Pixel-level labels at test time" (p.19).
- **vs. previous / key difference**: L08 asked for boxes from image labels (WSOD). L09 asks for pixel masks from weaker labels (WSSS), so the output is even denser than the label.
- **Keywords**: semantic segmentation, pixel-level labels, image-level labels, directly supervised, indirectly supervised, training time vs test time
- **Definition ↔ trap**: "Weakly supervised segmentation is indirectly supervised: image-level labels at training time, pixel-level labels at test time." ↔ "Weakly supervised segmentation uses pixel-level labels at training time and image-level labels at test time."
- 한 줄: train엔 image label, test엔 pixel mask. 정답 mask를 직접 안 주니까 indirectly supervised야.

#### Two sources of information: priors and hints (Slide credit: Rodrigo Benenson, p.5–17)
- **Problem**: With only weak labels, the model needs extra information to decide which pixels belong to the object.
- **Core idea**: "There are only two sources of information". **Priors**: "what do I believe to be true independent of any particular image sample" — size, location, shape (p.6), number of instances, contrast (p.7), boundaries, saliency (p.8), class distribution (p.9), similarity across images, similarity with external images (p.10). **Hints**: "indirect supervision received for each image" — image (video) label, image caption (p.11–12), click inside object (p.13), object bounding boxes (p.14), object extreme points (p.15), scribbles (p.16), eye gaze (p.17).
- **vs. previous / key difference**: A prior is shared by all images and comes from belief. A hint is given per image by an annotator. Hints range from cheap (image label) to rich (boxes, scribbles).
- **Keywords**: priors, hints, size, location, shape, number of instances, contrast, boundaries, saliency, class distribution, similarity across images, image caption, click, extreme points, scribbles, eye gaze
- **Definition ↔ trap**: "Hints are indirect supervision received for each image." ↔ "Priors are indirect supervision received for each image."
- 한 줄: prior는 사진과 상관없이 믿는 것, hint는 사진마다 받는 간접 label.

#### Gray box approach: gradient-based saliency (Simonyan et al., ICLR 2014 workshop ← slide엔 "Simonyan et. al 2014", p.20–21, 23)
- **Problem**: An image classifier says what is in the image, but not where.
- **Core idea**: "Utilize the internal information in the network": it "identifies which areas the model focused on for classification by leveraging the activations or gradients within the CNN". Step 1) Train an ImageNet classifier. Step 2) "Calculate how much the score changes when the input is slightly modified", i.e. the gradient of the class score with respect to the input pixels.
- **vs. previous / key difference**: It needs no change to the network, but "it is extremely noisy" because "the gradient measures sensitivity at the level of individual pixels, resulting in a 'salt-and-pepper' appearance". Key issue (p.23): "Asking apples from the oranges tree" — the "Classifier was not built nor trained to segment objects", so it "highlights only the specific regions necessary for classification rather than the entire object".
- **Keywords**: gray box, internal information, activations, gradients, score change, saliency map, salt-and-pepper, extremely noisy, asking apples from the oranges tree
- **Definition ↔ trap**: "Gradient saliency is noisy because the gradient measures sensitivity at the level of individual pixels." ↔ "Gradient saliency is smooth because the gradient measures sensitivity at the level of whole objects."
- 한 줄: 입력을 살짝 바꿀 때 class 점수가 얼마나 변하나(gradient)로 위치를 보는데, 픽셀 단위라 salt-and-pepper처럼 지저분해.

#### SmoothGrad (Smilkov et al., arXiv 2017, p.22)
- **Problem**: A single input gradient is noisy.
- **Core idea**: Step 1) Train a standard CNN classifier. Step 2) Add small random noise to the images. Step 3) Calculate the gradient for each. Step 4) Average. "calculating the gradient multiple times and averaging it removes noise and yields a more meaningful saliency map."
- **vs. previous / key difference**: Plain gradient saliency uses one gradient of the clean image. SmoothGrad averages gradients over several noisy copies. It is still a gray box method on an unchanged classifier, so the p.23 limitation remains.
- **Keywords**: SmoothGrad, random noise, gradient for each noisy copy, average, saliency map
- **Definition ↔ trap**: "SmoothGrad adds noise to the input several times and averages the resulting gradients." ↔ "SmoothGrad averages several noisy images first and then computes a single gradient."
- 한 줄: 입력에 noise를 섞은 사본마다 gradient를 구해서 평균 내면 깨끗해져.

#### White box approach: CAM, Class Activation Mapping (Zhou et al., CVPR 2016 ← slide엔 "Zhou et al. 2016", p.24–26)
- **Problem**: Gray box maps need separate gradient calculations and are noisy.
- **Core idea**: Change the classifier so that it keeps spatial information. Step 1) "eliminate the FC layer". Step 2) "add GAP (Global Average Pooling)". Step 3) "add a 1×1 convolution that performs a linear combination of the features". The class activation map of a class is the weighted sum of the last conv feature maps with that class's weights: $M_c(x,y)=\sum_k w_k^c f_k(x,y)$ (p.25 figure: $w_1\ast$map$_1 + w_2\ast$map$_2 + \dots + w_n\ast$map$_n$; formula from the paper). "since the network itself is designed to preserve spatial information, activation maps can be obtained directly without the need for separate gradient calculations." It is "Designed to Generate Per-Class Maps" (p.26: one CAM for each of the top 5 predicted classes).
- **vs. previous / key difference**: Gray box reads gradients of an unchanged classifier. White box (CAM) redesigns the network (GAP + linear layer), so the map comes from a forward pass with no gradient computation.
- **Keywords**: white box, eliminate FC layer, GAP, 1×1 convolution, linear combination, class weights $w_k^c$, class activation map, per-class maps, no separate gradient calculation
- **Definition ↔ trap**: "CAM obtains activation maps directly because the network is designed to preserve spatial information." ↔ "CAM needs a separate backward pass to compute input gradients for each class."
- 한 줄: FC를 빼고 GAP + 선형 결합을 넣으면, class weight로 feature map을 더하는 것만으로 class별 위치 지도가 나와.

#### Seeds: thresholding class maps into training data (p.27)
- **Problem**: A CAM is a continuous score map, not a pixel label.
- **Core idea**: "The Class Maps are Thresholded, to Generate Training Data". "High value scores ➝ Foreground areas", "Low value scores ➝ Background areas". "(This confident regions are commonly named 'seeds')" (slide grammar kept).
- **vs. previous / key difference**: The seeds become pseudo labels for training a segmentation network. Only confident regions are labeled (interpretation: the in-between pixels are left out).
- **Keywords**: threshold, foreground, background, confident regions, seeds, training data, pseudo label
- **Definition ↔ trap**: "High CAM scores become foreground seeds and low scores become background." ↔ "Low CAM scores become foreground seeds and high scores become background."
- 한 줄: CAM을 threshold로 잘라서 확실한 곳만 foreground/background seed로 써.

#### CAM's two problems: "Good, but not good enough" (p.28–29)
- **Problem**: CAM seeds are useful but limited: "1. Resulting masks are not sharp" and "2. Focused on discriminative area only".
- **Core idea**: The following slides (p.29–41) are a list of fixes. For problem 1: "Increase top layers resolution" (p.29), "Use boundary-aware propagation" (p.30, SEC), "Use transfer learning" with saliency cues (p.33, Oh), "Enforce equivariance" (p.35, SEAM). For problem 2: "Let us play peek-a-boo!" (Hide-and-Seek, p.37–38) and "Let us play adversarial peek-a-boo!" (adversarial erasing, p.39–41).
- **vs. previous / key difference**: Problem 1 is about **boundaries** (masks are coarse). Problem 2 is about **extent** (only the most discriminative part, such as a face, lights up).
- **Keywords**: not sharp, discriminative area only, top layers resolution, boundary-aware propagation, transfer learning, equivariance, peek-a-boo, adversarial peek-a-boo
- **Definition ↔ trap**: "CAM masks are not sharp and focus on the discriminative area only." ↔ "CAM masks have sharp boundaries but cover too much background."
- 한 줄: CAM의 두 문제는 경계가 흐린 것과 가장 눈에 띄는 부분만 잡는 것.

#### SEC: Seed, Expand, Constrain (Kolesnikov & Lampert, ECCV 2016, p.30–32)
- **Problem**: CAM limitations: "Activation maps are small and coarse", "Focus only on discriminative regions", "Poor object boundaries".
- **Core idea**: "Three complementary losses" train a segmentation CNN. **1. Seeding Loss**: "Use CAM as reliable foreground seeds", "Preserve highly confident object regions". **2. Expansion Loss**: "Encourage predictions to expand beyond the seeds", "Use image-level labels via Global Weighted Rank Pooling (GWRP)". **3. Constrain-to-boundary Loss**: "Refine predictions using CRF", "Encourage masks to align with image boundaries". Summary: "Seed: Preserve reliable CAM activations. Expand: Grow seeds to cover the entire object using image-level supervision. Constrain: Refine object boundaries with CRF-based regularization." (paper) Foreground seeds come from CAM (scores above 20% of the maximum) and background seeds from a saliency map; the seeding loss is a cross-entropy on seed pixels only, and the constrain loss is a KL divergence between the network output and its CRF-refined version. The CRF has no learned weights, but the paper back-propagates through it ("For computing gradients of the fully-connected CRF we employ the procedure from [34]", Sec. 3.2); the gray arrows on p.30 also pass through the CRF.
- **vs. previous / key difference**: Using thresholded CAM seeds directly as labels keeps both CAM problems. SEC keeps the seeds, grows them with image-level labels, and pulls the result to image boundaries in one training objective. The slide files it under "Use boundary-aware propagation" (p.30).
- **Keywords**: seeding loss, expansion loss, constrain-to-boundary loss, GWRP, CRF, weak localization, segmentation CNN, downscale
- **Definition ↔ trap**: "SEC's expansion loss uses image-level labels via GWRP to grow predictions beyond the seeds." ↔ "SEC's expansion loss uses a CRF to shrink predictions to the seeds."
- 한 줄: seed는 지키고(Seed), image label로 키우고(Expand), CRF로 경계에 맞춰(Constrain).

#### Saliency-guided weak supervision (Oh et al., CVPR 2017, p.33–34)
- **Problem**: CAM "Provides class-specific localization" but "Covers only discriminative regions".
- **Core idea**: Saliency "Provides complete object extent" but is "Class-agnostic foreground estimation". "Combine CAM and saliency to generate class-specific pseudo masks". **Seeder**: "Generate class-specific seeds from CAM." **Saliency**: "Estimate foreground regions." **Guide Labeller**: "Fuse both cues into pseudo masks." **Segmentation CNN**: "Learn dense pixel-wise predictions." The slide calls this "Use transfer learning" and "We could also use saliency cues" (p.33). (paper) The saliency model is trained on a separate dataset, so its knowledge is transferred.
- **vs. previous / key difference**: SEC grows seeds inside the same task. Oh borrows an external, class-agnostic cue (saliency) that already knows the full object extent, and lets CAM decide the class.
- **Keywords**: saliency, class-agnostic, class-specific, seeder, guide labeller, segmenter convnet, dense classifier loss, transfer learning, pseudo masks
- **Definition ↔ trap**: "CAM gives class-specific localization, and saliency gives a class-agnostic foreground with complete extent." ↔ "Saliency gives class-specific localization, and CAM gives a class-agnostic foreground with complete extent."
- 한 줄: class는 CAM이, 물체 범위는 saliency가 맡아서 합친 pseudo mask로 학습해.

#### SEAM: equivariance for CAMs (Wang et al., CVPR 2020, p.35–36)
- **Problem**: "CAMs are often coarse and inconsistent", and "Small input transformations can produce different activation maps".
- **Core idea**: "Activation maps should be equivariant to the input" (p.35). "Key idea: Enforce Equivariance": "Apply geometric transformations (e.g., affine transform)", "Predict CAMs for both original and transformed images", "Enforce consistency after compensating for the transformation". A Siamese network shares the CNN. **PCM** (Pixel Correlation Module) "propagates CAM activations to other pixels within the same object by utilizing pixel-wise affinity among CNN features". Training objective: **Classification Loss** ("Preserve image-level classification performance"), **Equivariant Regularization (ER) Loss** ("Encourage transformation-consistent CAMs"), **Cross-view Consistency (ECR) Loss** ("Align CAMs across different views"). (paper) SEAM = Self-supervised Equivariant Attention Mechanism, and the paper names ECR "Equivariant Cross Regularization" ← slide엔 "Cross-view Consistency (ECR)". The figure uses L1 for ER and ECR.
- **vs. previous / key difference**: Plain CAM is trained only by classification, so nothing ties the maps of a transformed image together. SEAM adds a self-supervised constraint: transform the CAM of the original and it should match the CAM of the transformed image. This is the L08 equivariance prior (L08 p.29) applied to CAMs.
- **Keywords**: equivariance, affine transform, Siamese network, PCM, pixel-wise affinity, classification loss, ER loss, ECR loss, L1, transformation-consistent
- **Definition ↔ trap**: "SEAM enforces that CAMs are consistent after compensating for the transformation (equivariance)." ↔ "SEAM enforces that CAMs stay unchanged when the image is transformed (invariance)."
- 한 줄: 사진을 변환하면 CAM도 똑같이 변환돼야 한다(equivariance)는 규칙으로 CAM을 일관되게 만들어.

#### Hide-and-Seek (Singh & Lee, ICCV 2017 ← slide엔 "Wang et al. CVPR 2020", p.37–38)
- **Problem**: "CAM activates only the most discriminative regions."
- **Core idea**: "Solution (Hide-and-Seek)": "Randomly hide image patches during training", "Encourage learning from the remaining visible parts", "Generate more complete localization maps". Effect: "The classifier is forced to discover other visible object parts" and "CAM gradually covers a larger portion of the object." "Random hiding encourages the network to discover complementary object parts instead of relying on a single discriminative region." The figure splits the training image into S×S patches and hides a different random set each epoch. p.38 "Let us play peek-a-boo!" compares AlexNet-GAP and HaS heatmaps. (paper) Hiding is used only in training; the full image is used at test time.
- **vs. previous / key difference**: The fixes for problem 1 refine boundaries. Hide-and-Seek attacks problem 2 by changing the training input, so the network cannot rely on one part.
- **Keywords**: Hide-and-Seek (HaS), randomly hide patches, peek-a-boo, complementary object parts, more complete localization maps, grid of patches, epoch
- **Definition ↔ trap**: "Hide-and-Seek randomly hides image patches during training." ↔ "Hide-and-Seek hides the most discriminative region found by the CAM."
- 한 줄: 학습 때 patch를 무작위로 가리면 얼굴이 가려진 날엔 몸통을 보고 맞혀야 해서 CAM이 넓어져.

#### Adversarial erasing, "adversarial peek-a-boo" (Wei et al., CVPR 2017 ← slide엔 "Wei et al. 2017", p.39–41)
- **Problem**: CAM covers only the discriminative area, and random hiding does not choose what to hide.
- **Core idea**: "adversarial instead of random erasures". A classification network produces a heatmap $H_t$. It is thresholded into the mined region $F_t$, which is erased from the image: $I_{t+1}$ = $I_t$ minus $F_t$. The network is trained again on the erased image, so it must find another region (steps $t = 1, 2, 3$, "Recurrent"). The mined regions together form "The Mined Object Region" (p.39 figure). p.40 shows AE-Step1–3 heatmaps and the erased regions in gray; p.41 shows segmentation results (AE-PSL). (paper) Each step trains a new classification network, and PSL = prohibitive segmentation learning.
- **vs. previous / key difference**: Hide-and-Seek hides **random** patches. Adversarial erasing erases **the region the classifier currently relies on most**, step by step.
- **Keywords**: adversarial erasing, AE, peek-a-boo, heatmap, threshold, mined region, erase, recurrent, AE-Step, mined object region, AE-PSL
- **Definition ↔ trap**: "Adversarial erasing removes the currently most discriminative region so the classifier must discover new object regions." ↔ "Adversarial erasing removes random patches so the classifier must discover new object regions."
- 한 줄: 지금 제일 센 곳을 지우고 다시 학습하길 반복해서, 지운 영역을 모으면 물체 전체가 돼.

#### Takeaways: from image-level to pixel-level labels (p.42)
- **Problem**: Which of these ideas actually work?
- **Core idea**: "Training a classifier, and hoping to get segmentations out of it ✗". "Using spatial continuity priors will help, but to a limit ~". "The training can be modified to promote covering the object extent ✔". "With careful changes it is possible to obtain significant improvements ~". "⇒ How far can we go from image-level to pixel-level labels ?"
- **vs. previous / key difference**: Reading a plain classifier (gray box) is marked ✗. Changing training to cover the object extent (e.g. hiding, erasing) is marked ✔.
- **Keywords**: classifier, spatial continuity priors, object extent, careful changes
- **Definition ↔ trap**: "Training a classifier and hoping to get segmentations out of it does not work well." ↔ "Training a plain classifier is enough to get good segmentations out of it."
- 한 줄: 분류기만 학습하고 segmentation을 기대하면 안 되고, 물체 전체를 덮도록 학습을 바꿔야 해.

#### Webly supervised learning (Shen et al., CVPR 2018, p.43–52)
- **Problem**: Manual labels are expensive, and CAMs from a target-domain classifier are incomplete.
- **Core idea**: Webly supervised learning is "A learning method that uses data collected from the web as supervision". It collects images "directly from web search engines", "Enables large-scale learning without manual annotation", but "Labels are noisy, ambiguous, and incomplete", so "Learning must be robust to noisy supervision" (p.44). Pipeline (p.45): 1. Train an image classifier (Model-T) on clean image-level labels. 2. Use Model-T to filter noisy web images. 3. Train Web-SEC (pixel labeler) using the filtered web images. 4. Apply Web-SEC to generate pixel labels for the target images. 5. Use Model-T to produce CAMs on the target images. 6. Fuse the two label sources and train the final segmentation model. Key point (p.47): "web images are much cleaner—typically containing a single centered object—so approximate segmentation masks can be generated automatically", and the network trained on them "learns generic object shapes and can later be transferred to the target dataset".
- **vs. previous / key difference**: "Unlike CAM-based methods, Web-SEC actually learns a pixel classifier." The figure shows two domains: Model-T (target) **filters** the web data, and Model-W (web) **enhances** the target side. (paper) The paper calls this bi-directional transfer between the target domain and the web domain.
- **Keywords**: webly supervised, web search engines, noisy labels, Model-T, Model-W, Web-SEC, pixel labeler, filter, enhance, single centered object, fuse
- **Definition ↔ trap**: "Webly supervised learning trades annotation cost for label noise." ↔ "Webly supervised learning trades label noise for higher annotation cost."
- 한 줄: 웹 사진은 물체 하나가 가운데 있어서 mask를 자동으로 얻기 쉬워. 거기서 pixel labeler를 배우고 target 사진의 CAM과 합쳐.

#### Boxly supervised learning: "Convnets are robust to noise" (Khoreva et al., CVPR 2017, p.53–61)
- **Problem**: "From box-level labels to pixel-level instance labels" (p.54). "What we want" is object masks; "What we have" is boxes (p.55).
- **Core idea**: "Convnets are robust to noise. Let us use that !" "Initially, training is performed using a noisy mask, but the CNN's predictions are then used as pseudo-labels for retraining." "Segmentation networks are robust to noisy supervision", "Approximate masks are sufficient for training", "Iteratively refine pseudo masks during training", "Better masks lead to better segmentation" (p.56). Starting from filled rectangles, the output improves after 1, 5, 10 training rounds (p.57). Better initial masks (20% Bbox, MCG, Grabcut+, MCG ∩ Grabcut+) start higher (p.58–59). "We reach ~95% of full supervision by using GrabCut++" (p.60) ← slide 그래프 범례는 "Grabcut+", "MCG ∩ Grabcut+"(표는 "M ∩ G+"). (paper) The ~95% is reached with MCG ∩ GrabCut+. (paper) Between rounds the predictions are cleaned with the boxes (outside-box pixels reset, CRF), and GrabCut+ uses HED boundaries instead of color differences.
- **vs. previous / key difference**: Image-level methods must find the object's location and extent. Box labels already give location, so the remaining job is the shape inside the box, done by recursive self-training.
- **Keywords**: boxly supervised, box-level labels, noisy mask, pseudo-labels, retraining, training rounds, rectangles, 20% Bbox, MCG, GrabCut+, ~95% of full supervision
- **Definition ↔ trap**: "Box-supervised training starts from noisy masks and uses the CNN's own predictions as pseudo labels for retraining." ↔ "Box-supervised training uses the boxes as fixed labels in every round and never updates them."
- 한 줄: 네모를 대충 mask로 써서 학습하고, 예측을 다음 round의 label로 쓰길 반복해. 시작 mask를 좋게 하면(슬라이드 제목은 GrabCut++, 그림은 MCG ∩ GrabCut+) full supervision의 ~95%.

#### Summary (p.61)
- **Problem**: What to remember from WSSS.
- **Core idea**: "Many priors and hints have been explored". "Exploit all available priors, explore new information sources". "Do not underestimate the power of transfer learning (and webly supervision)". "Current techniques are quite effective, and ride the wave of better network architectures".
- **vs. previous / key difference**: Not a method. It ties the lecture together: priors and hints (p.5–17), CAM fixes (p.28–41), web data (p.43–52), boxes (p.53–60).
- **Keywords**: priors, hints, new information sources, transfer learning, webly supervision, better network architectures
- **Definition ↔ trap**: "Do not underestimate the power of transfer learning (and webly supervision)." ↔ "Transfer learning and webly supervision add little to weakly supervised segmentation."
- 한 줄: prior와 hint를 다 쓰고, transfer learning과 web data를 얕보지 마.

#### CD-CLIP: class distributions for CAM completeness and boundaries (Yang et al., CVPR 2026, p.62–74)
- **Problem**: "Beyond CAM" (p.62): "CAM activates only the most discriminative regions" and "CAM boundaries are coarse and inaccurate". Problem 1 "Incomplete activation". Problem 2 "Inaccurate boundaries": "Affinity propagation may spread activation" and "Foreground activation can cross class boundaries" (p.64). Conventional affinity "Uses feature or attention similarity between patches", but "Similar appearance does not always imply the same class" (p.65).
- **Core idea**: "A patch is characterized not only by its target-class score, but by its distribution over all classes" (target classes + super-classes, p.65, 67). **CDA** (Class Distribution Aware, p.66 figure): compare two patch distributions with JS divergence ("Small JS divergence: similar class distributions"), "Correct the original affinity", "Propagate CAM activation" (head → body). $S_d = \frac{1 - D_{JS}(\mathrm{Softmax}(S_a)\,\|\,\mathrm{Softmax}(S_a)^\top)}{\tau}$, $A_d = \mathrm{Softmax}(S_d)\cdot A_{init}$, $M^c_{re} = M^c_{init}\cdot (A_d)^t$ (p.69). **SBE** (Super-class Boundary Exploration, p.66 figure): "Use the CLIP super-class CAM as a semantic seed and average the corresponding DINO features": $f_s^n = \mathrm{CAP}(M_s^n \odot F_d)$, then "Compare the prototype with every DINO patch": $M_p^n = \mathrm{ReLU}(\mathrm{CosSim}(f_s^n, F_d))$ (p.70). Loss $\mathcal{L} = \mathcal{L}_{seg} + \lambda_1\mathcal{L}_b$, with $\mathcal{L}_b = \mathrm{Dice}(P, Y_s)$ only "if $|C_p| \ge 2$" (p.72). ← 슬라이드는 $S_a$, $A_{init}$, $\tau$, $t$, $M^c_{init}$, $F_d$, $M_s^n$를 정의하지 않아. 해석(p.66 그림 기준): $A_{init}$ = MHSA에서 온 initial affinity, $\tau$ = temperature, $t$ = 전파 횟수, $F_d$ = DINO features, $M_s^n$ = super-class CAM. 시험엔 식 전체보다 "JS로 affinity를 보정한 뒤 곱해서 CAM을 전파"만.
- **vs. previous / key difference**: Conventional affinity compares appearance; CDA compares class distributions, so it connects same-class patches without leaking across classes. "CDA significantly improves the CAM mIoU from 70.1 to 80.3"; SBE helps the final segmentation more than the CAM "because SBE contributes to boundary learning within the decoder" (p.73). "Better WSSS requires both knowing which patches belong together and knowing where their relationship should stop." (p.74)
- **Keywords**: CLIP, DINO, class distribution, target classes, super-classes, JS divergence, affinity, MHSA, CDA, super-class prototype, prototype CAM, CAP (class average pooling), SBE, boundary-enhanced loss, Dice, frozen encoders
- **Definition ↔ trap**: "CD-CLIP compares the class distributions of two patches with JS divergence to decide their affinity." ↔ "CD-CLIP compares only the target-class scores of two patches to decide their affinity."
- 한 줄: patch를 target class 점수 하나가 아니라 class 분포 전체로 비교해서 CAM을 넓히고(CDA), DINO prototype으로 어디서 멈출지 정해(SBE).

#### Learning from the Web for weakly-supervised incremental segmentation (Liu et al., ECCV 2024, p.75–85)
- **Problem**: "Can a segmentation model learn new classes from the web without storing its original training images?" In the new scenario "Only the initial model is retained", "Original training images are no longer accessible", and "New and old classes must be learned from web images" (p.77). "Three challenges": web images have a different distribution, "Search queries provide noisy single-class labels", and "Learning new classes causes forgetting of old classes" (p.78).
- **Core idea**: "Language is used for querying, labeling, filtering, and rehearsal" (p.80). ① Retrieve web images (query with new class names; retrieve rehearsal images using stored captions). ② Filter noisy web images ("Domain filtering removes out-of-distribution images", "Caption filtering removes semantically irrelevant images"). ③ Generate supervision ("Captions are converted into multi-label supervision", "The previous model produces pixel-level pseudo-labels"). ④ Update the model (learn new classes, "Rehearse old classes without storing original images"). "The class name retrieves images; the caption determines their labels" (p.81). For old classes: "Store Captions, Not Images": Old image → stored caption q' → web search → rehearsal image (p.82), then verify by captioning the retrieved image (q'') and comparing nouns (p.83).
- **vs. previous / key difference**: Conventional WILSS keeps curated dataset images and gives only image-level labels for new classes, with a localizer making pseudo labels (p.79). Here "Web images replace curated incremental data, while captions replace reliable manual image labels" (p.79), and "The web is not only a source of new data. It can serve as an external semantic memory" (p.85). (paper) WILSS = Weakly Incremental Learning for Semantic Segmentation (task from Cermelli et al., CVPR 2022), and the domain filter is a Fourier-based domain discriminator.
- **Keywords**: incremental learning, WILSS, forgetting, rehearsal, web retrieval, domain filtering, caption filtering, caption labeling, multi-label supervision, stored captions, external memory, pseudo labels, 10–10 / 15–5 / 10–1
- **Definition ↔ trap**: "The method stores captions of old images, not the images, and uses them to retrieve rehearsal images from the web." ↔ "The method stores the original training images and replays them for rehearsal."
- 한 줄: 옛 사진 대신 caption만 저장해서 웹에서 비슷한 사진을 다시 찾아 복습하고, 새 class도 웹 사진 + caption label로 배워.

#### WISH: heterogeneous weak labels in SAM's prompt space (Kweon & Yoon, CVPR 2025 ← slide에 cite 없음, p.86–95)
- **Problem**: "Under a fixed annotation budget, should every image receive the same type of weak label?" (p.86). In homogeneous supervision "Every training image uses the same weak label type": "Tags are cheap but provide no localization", "Boxes are informative but expensive", "Points provide an intermediate level of supervision" (p.87).
- **Core idea**: Heterogeneous supervision: "Different images may use different weak label types" ($Y_i^{\mathrm{Hetero}} = Y_i^t$ or $Y_i^p$ or $Y_i^b$), and "A single model learns from all label types" (p.87). "SAM's prompt space serves as a common representation for heterogeneous supervision": point prompt → point latent, box prompt → box latent, tag → converted point prompt, and the model predicts $\hat{Z} = \mathcal{H}_{\mathrm{prompt}}(Q)$ from Mask2Former object queries (p.88). Matching: class ($\mathrm{Cost}_{\mathrm{cls}}^{i,j} = \hat{y}^i_{\mathrm{cls}}(c^j)$), prompt ($\mathrm{KLD}(\hat Z^i, Z^j)$), mask ("Select the SAM candidate mask closest to the predicted instance mask", $\min_{n\in\{1,2,3\}} d(\hat M^i, M^{j,n}_{\mathrm{SAM}})$), combined $\alpha\,\mathrm{Cost_{cls}} + \beta\,\mathrm{Cost_{prompt}} + \gamma\,\mathrm{Cost_{mask}}$; "Hungarian matching assigns predictions to weakly labeled instances" (p.89–90). Tags become prompts through CAM peaks: "Local maxima are extracted from each class activation map", "Each selected CAM peak becomes a positive point prompt", "SAM generates an instance mask from each point" (p.91). The CAM comes from a trainable head, $A = \mathcal{H}_{\mathrm{cam}}(F)$, and self-enhancement trains it with $\mathcal{L}_{\mathrm{self}} = \mathcal{L}_{\mathrm{bce}}(A, \hat M_c)$, using the model's predicted masks as the target (p.91, 94). ← slide p.91 step 3("Improve CAMs with Model Predictions") 본문은 step 2 bullet 3개를 그대로 복붙한 슬라이드 오류야. 실제 내용은 $\mathcal{L}_{\mathrm{self}}$ 식과 p.94 "Current instance masks refine the CAM".
- **vs. previous / key difference**: "Conventional WSIS" "Chooses one weak label type for the entire dataset" and "Treats tags, points, and boxes as separate settings". WISH "Combines different label types in one model" and "Achieves better cost–performance trade-offs" (p.95). "Cheap labels provide breadth, while strong labels provide spatial precision" (p.93). "The optimal supervision strategy may be a portfolio of weak labels, not a single annotation type." (p.95)
- **Keywords**: heterogeneous supervision, homogeneous supervision, tags, points, boxes, SAM, prompt space, prompt latent, Mask2Former object queries, class matching, prompt matching, mask matching, Hungarian matching, CAM peaks, self-enhancement, annotation budget, WSIS
- **Definition ↔ trap**: "WISH uses SAM's prompt space as a common representation so that tags, points, and boxes can supervise one model." ↔ "WISH trains a separate model for each weak label type and picks the best one."
- 한 줄: tag·point·box를 SAM의 prompt 공간으로 옮겨서 한 모델이 섞인 label을 다 배워. 같은 예산이면 섞는 게 더 나을 수 있어.

### Must-know definitions & distinctions
- **Semantic segmentation**: predict a class for every pixel. The output of WSSS at test time ("Pixel-level labels at test time", p.19).
- **Fully vs weakly supervised**: **directly** supervised with pixel masks vs **indirectly** supervised with weaker labels (p.4).
- **Prior vs hint**: "what do I believe to be true independent of any particular image sample" vs "indirect supervision received for each image" (p.5).
- **Hint types**: image (video) label, image caption, click inside object, object bounding boxes, object extreme points, scribbles, eye gaze (p.11–17).
- **Gray box vs white box**: read activations or gradients of a normal classifier vs redesign the network so maps come out directly (CAM) (p.20, 24–25).
- **Gradient saliency**: how much the class score changes when the input is slightly modified; "extremely noisy", "salt-and-pepper" (p.21).
- **SmoothGrad**: add small random noise, compute the gradient for each copy, average (p.22).
- **GAP (Global Average Pooling)**: averages each feature map over all positions into one number, replacing the FC layer in CAM (p.24).
- **CAM**: the class-weighted sum of the last conv feature maps; one map per class, no separate gradient calculation (p.25–26).
- **Seeds**: confident regions of a thresholded class map; high scores → foreground, low scores → background (p.27).
- **Not sharp vs discriminative only**: CAM's boundary problem vs its extent problem (p.28).
- **Seeding vs expansion vs constrain-to-boundary loss (SEC)**: keep confident CAM regions vs grow beyond the seeds with image labels (GWRP) vs align with image boundaries via CRF (p.31).
- **GWRP**: Global Weighted Rank Pooling, the pooling that connects pixel predictions to image-level labels in the expansion loss (p.31). (paper) It sorts scores and weights them with decaying weights, so it lies between max and average pooling.
- **CRF**: refines predictions so that masks follow image boundaries; used in SEC's constrain-to-boundary loss (p.31).
- **Saliency (Oh) vs CAM**: class-agnostic foreground with complete object extent vs class-specific localization of discriminative regions (p.34).
- **Gradient saliency map vs saliency (Oh)**: a map of input sensitivity of a classifier (p.21–22) vs a foreground estimate from a saliency model (p.34). Same word, different things.
- **Equivariance (SEAM)**: CAMs should change along with the input transformation; "Enforce consistency after compensating for the transformation" (p.35–36).
- **PCM**: "propagates CAM activations to other pixels within the same object by utilizing pixel-wise affinity among CNN features" (p.36).
- **ER loss vs ECR loss**: transformation-consistent CAMs vs CAMs aligned across different views (p.36).
- **Hide-and-Seek vs adversarial erasing**: **random** patch hiding vs erasing the **currently mined discriminative** region, step by step (p.37, 39).
- **Webly supervised learning**: uses data collected from the web as supervision; trades annotation cost for label noise (p.44).
- **Model-T vs Web-SEC**: image classifier trained on clean target image-level labels (filters web images, makes CAMs) vs pixel labeler trained on filtered web images (p.45).
- **Boxly supervised learning**: from box-level labels to pixel-level labels by recursive retraining on the network's own predictions (p.54–56).
- **Training round (Khoreva)**: one cycle of training on the current masks and replacing them with the network's predictions (p.56–57).
- **Class distribution (CD-CLIP)**: a patch's scores over all target classes and super-classes, not just the target-class score (p.65, 67).
- **JS divergence**: measures how different two distributions are; small = similar class distributions (p.69).
- **CDA vs SBE**: completes the CAM by distribution-based affinity vs stops it at boundaries with DINO super-class prototypes (p.74).
- **Super-class prototype**: the average of DINO features inside the CLIP super-class CAM, $f_s^n = \mathrm{CAP}(M_s^n \odot F_d)$ (p.70).
- **Boundary-enhanced loss**: $\mathcal{L}_b = \mathrm{Dice}(P, Y_s)$ only when $|C_p| \ge 2$, i.e. two or more distinct super-classes (p.72).
- **Conventional WILSS vs web setting (Liu)**: curated images for new classes and image labels vs web images, caption labels, and no stored original images (p.79).
- **Rehearsal by captions**: store captions of old images, search the web with them, keep results whose new caption has nouns of a similar semantic family (p.82–83).
- **Domain filtering vs caption filtering**: removes out-of-distribution images vs removes semantically irrelevant images (p.80).
- **Homogeneous vs heterogeneous supervision**: every image has the same weak label type vs different images may use different types (p.87).
- **SAM prompt space (WISH)**: the shared latent where points and boxes are mapped; tags are converted to point prompts first (p.88).
- **Class vs prompt vs mask matching**: what it is vs where it is vs which SAM mask fits it best (p.90).

---

<a id="10"></a>

## 10. Active Learning I

### Core ideas

#### Active learning: motivation, goal, workflow (p.4–5)
- **Problem**: "We often have… Huge amounts of unlabeled data / Only a limited labeling budget / Human annotation is expensive and time-consuming". Key question: "If we can label only a small subset, which samples should we choose?" (p.4)
- **Core idea**: Let the model choose which unlabeled samples a human should label. "Goal of Active Learning: Select the most informative unlabeled samples / Maximize model improvement with minimum annotation cost" (p.4). Objective: "Achieve the highest accuracy / With the fewest labeled examples". Workflow: "Select informative samples → Human annotation → Retrain the model → Repeat" (p.5).
- **vs. previous / key difference**: (보충) Semi-supervised (L06–L07) and weakly supervised (L08–L09) learning keep the labels they are given and fill the gap with targets the model makes itself (pseudo labels, CAM seeds). Active learning keeps true human labels but spends the labeling budget only on samples the model selects.
- **Keywords**: unlabeled data, limited labeling budget, annotation cost, most informative samples, select → human annotation → retrain → repeat
- **Definition ↔ trap**: "Active learning selects the most informative unlabeled samples for human annotation and retrains the model." ↔ "Active learning labels the selected samples with the model's own predictions and retrains on them."
- 한 줄: label 예산이 적으니, 어느 sample에 사람 label을 달지 모델이 골라. 고르고 → 사람이 달고 → 다시 학습 → 반복.

#### Notations and the acquisition function (p.6–7)
- **Problem**: "Which unlabeled sample should we label next?" (p.7) Unlabeled samples need a number that ranks them.
- **Core idea**: An acquisition function "Assigns an informativeness score to each unlabeled sample" (p.7). Notation (p.6): $K$ = number of classes; $(\mathbf x^l, y)\sim\mathcal X$, $y\in\{0,1\}^K$ = labeled set with one-hot labels; $\mathbf u\sim\mathcal U$ = unlabeled set; $\mathcal D=\mathcal X\cup\mathcal U$; $U(\mathbf x)$ = "Scoring function for active learning selection"; $P_\theta(y|\mathbf x)$ = softmax classifier; $\hat y=\arg\max_{y\in\mathcal Y}P_\theta(y|\mathbf x)$ = most confident prediction; $B$ = "Labeling budget (the maximum number of samples to label)"; $b$ = "Batch size". "The process of identifying the most valuable examples to label next is referred to as 'sampling strategy' or 'query strategy'." (p.7)
- **vs. previous / key difference**: (보충) In FixMatch-style pseudo labeling, a confidence score decides which unlabeled samples are **trusted** (high confidence). In uncertainty-based active learning, a score decides which samples are **sent to a human**, usually the low-confidence ones.
- **Keywords**: acquisition function, informativeness score, scoring function $U(\mathbf x)$, sampling strategy, query strategy, labeling budget $B$, batch size $b$, $\hat y$
- **Definition ↔ trap**: "An acquisition function assigns an informativeness score to each unlabeled sample." ↔ "An acquisition function assigns an informativeness score to each labeled sample."
- 한 줄: $U(\mathbf x)$ = unlabeled sample마다 "label 달 가치" 점수. 이 점수로 다음에 label 달 sample을 고르는 절차가 sampling(query) strategy야.

#### Uncertainty sampling (p.9–10)
- **Problem**: "Not all unlabeled samples are equally informative." (p.9)
- **Core idea**: "Label the samples that the current model is least confident about." "Samples near the decision boundary often provide the greatest learning benefit." (p.9) The question is "How uncertain is this probability?" $P_\theta(y|\mathbf x)$, with "Three common measures: Least Confidence, Margin Sampling, Entropy" (p.10).
- **vs. previous / key difference**: It uses the predicted probabilities of **one** model. Query-by-committee (p.14) uses the disagreement of **several** models instead.
- **Keywords**: least confident, decision boundary, uncertainty region, greatest learning benefit, least confidence, margin, entropy
- **Definition ↔ trap**: "Uncertainty sampling labels the samples the current model is least confident about, near the decision boundary." ↔ "Uncertainty sampling labels the samples the current model is most confident about, far from the decision boundary."
- 한 줄: 지금 모델이 제일 헷갈려하는(decision boundary 근처) sample에 label을 달아.

#### Least Confidence (p.11)
- **Problem**: We need one uncertainty number from a softmax output.
- **Core idea**: Predict $\hat y=\arg\max_y P(y|x)$, then $U(x)=1-P(\hat y|x)$. "Uses only the highest predicted probability". "Lower confidence → Higher priority".
- **vs. previous / key difference**: It looks at the top-1 probability only. Margin looks at the top two (p.12), entropy at the whole distribution (p.13).
- **Keywords**: $\hat y$, top-1 probability, $1-P(\hat y|x)$, lower confidence, higher priority
- **Definition ↔ trap**: "Least confidence uses only the highest predicted probability; lower confidence gives higher priority." ↔ "Least confidence uses the whole distribution; higher confidence gives higher priority."
- 한 줄: 1등 확률만 봐. 1등 확률이 낮을수록($U$가 클수록) 먼저 골라.

#### Margin Sampling (p.12)
- **Problem**: Least confidence ignores how close the runner-up class is.
- **Core idea**: "Use the top two probabilities": $U(x)=P(\hat y_1|x)-P(\hat y_2|x)$. "Small margin → High uncertainty".
- **vs. previous / key difference**: The selection direction is reversed. For least confidence and entropy a **larger** $U$ is picked first; for margin the **smallest** $U$ is picked first. (보충) Some papers use the negative margin so that "pick the largest score" works for every measure.
- **Keywords**: top two probabilities, $\hat y_1$, $\hat y_2$, small margin, high uncertainty
- **Definition ↔ trap**: "In margin sampling, a small margin means high uncertainty." ↔ "In margin sampling, a large margin means high uncertainty."
- 한 줄: 1등과 2등 확률의 차이. 차이가 작을수록 헷갈리는 거라 먼저 골라 (이것만 작은 쪽을 골라).

#### Entropy Sampling (p.13)
- **Problem**: Least confidence and margin ignore most of the classes.
- **Core idea**: $U(x)=-\sum_y P(y|x)\log P(y|x)$. "Uses the entire probability distribution". "Higher entropy → Higher uncertainty".
- **vs. previous / key difference**: It uses all $K$ probabilities. (보충) With $K=2$ the three measures rank samples the same way, because each one depends only on the top-1 probability. With $K\ge3$ they can disagree, e.g. $(0.50, 0.49, 0.01)$ vs $(0.50, 0.25, 0.25)$: LC ties, margin picks the first, entropy picks the second.
- **Keywords**: Shannon entropy, entire probability distribution, higher entropy, higher uncertainty, uniform distribution = maximum entropy $\log K$
- **Definition ↔ trap**: "Entropy sampling uses the entire probability distribution; higher entropy means higher uncertainty." ↔ "Entropy sampling uses only the top two probabilities; lower entropy means higher uncertainty."
- 한 줄: 확률 분포 전체가 얼마나 퍼졌나. 고르게 퍼질수록(uniform에 가까울수록) entropy가 커서 먼저 골라.

#### Query-by-Committee, QBC (p.14–15)
- **Problem**: Uncertainty sampling trusts the probabilities of a single model.
- **Core idea**: "Instead of relying on a single model, measure uncertainty by disagreement among multiple models." "Train multiple models (committee) / Each model predicts independently / Select samples with the largest disagreement" (p.14). Figure: votes Cat 3, Dog 2 → "Vote distribution [3/5, 2/5]" → "Uncertainty (disagreement) High" → "Select this sample for labeling"; all members vote Dog → "Most models agree → low uncertainty". Disagreement is measured by "Voter Entropy / Consensus Entropy / KL Divergence" (p.15).
- **vs. previous / key difference**: Uncertainty sampling = how unsure **one** model is. QBC = how much **several** models disagree.
- **Keywords**: committee, multiple models, predict independently, votes, vote distribution, largest disagreement
- **Definition ↔ trap**: "QBC selects samples with the largest disagreement among committee members." ↔ "QBC selects samples on which the committee members agree the most."
- 한 줄: 모델 여러 개(committee)에게 투표시켜서, 의견이 제일 갈리는 sample에 label을 달아.

#### Voter Entropy (p.16)
- **Problem**: Turn committee votes into one disagreement score.
- **Core idea**: "Count committee votes": $U(x)=H\!\left(\frac{V(y)}{C}\right)$, where $C$ = "Number of models in the committee", $V(y)$ = "Number of committee members voting for class $y$", $\frac{V(y)}{C}$ = "Fraction of votes for class $y$", $\mathcal H(\cdot)$ = "Shannon entropy". "Only considers the predicted label of each model". "High vote diversity → High uncertainty".
- **vs. previous / key difference**: It uses labels only. A member that votes Cat with probability 0.51 counts the same as one with 0.99 (보충). Consensus entropy uses the probabilities.
- **Keywords**: votes, $V(y)$, $C$, fraction of votes, predicted label only, vote diversity
- **Definition ↔ trap**: "Voter entropy only considers the predicted label of each model." ↔ "Voter entropy uses the full probability distribution of each model."
- 한 줄: 표만 세서 표 비율의 entropy를 내. 표가 고르게 갈릴수록 커 (5명 중 3:2면 크고 5:0이면 0).

#### Consensus Entropy (p.17)
- **Problem**: Votes throw away how confident each member is.
- **Core idea**: "Average prediction probabilities": $P_C(y)=\frac1C\sum_{c=1}^{C}P_{\theta_c}(y|\mathbf x)$ ("Average probability over all committee members", $\theta_c$ = "Parameters of model $c$"), then $U(x)=H(P_C)$. "Uses the full probability distribution". "Measures uncertainty of the committee consensus".
- **vs. previous / key difference**: Voter entropy = entropy of the **vote fractions**; consensus entropy = entropy of the **averaged probabilities**. (보충) It is high both when members disagree and when all members agree on a flat distribution, so it cannot tell these two cases apart. The KL measure (p.18) and BALD (p.29) can.
- **Keywords**: average prediction probabilities, $P_C$, $\theta_c$, full probability distribution, committee consensus
- **Definition ↔ trap**: "Consensus entropy is the entropy of the members' averaged probabilities." ↔ "Consensus entropy is the average of the members' individual entropies."
- 한 줄: committee 확률을 먼저 평균 내고, 그 평균 분포의 entropy를 봐.

#### KL Divergence for QBC (p.18–19)
- **Problem**: Measure directly how far the members are from each other.
- **Core idea**: $U(x)=\frac1C\sum_{c=1}^{C}D_{KL}(P_{\theta_c}\,\|\,P_C)$. "Measures disagreement between each model and the committee average". "Larger KL → Larger disagreement". "How far each model's prediction is from the committee average." Summary table (p.19): Voter Entropy — "Final class labels only"; Consensus Entropy — "Full probability distributions"; KL Divergence — "Distance between distributions". Voter: "How many people chose which class?" / Consensus: "How much uncertainty is there on average?" / KL: "How much does each model differ from the average opinion?"
- **vs. previous / key difference**: It is zero whenever all members predict the same distribution, even a flat one. (보충, 유도) $\frac1C\sum_c D_{KL}(P_{\theta_c}\|P_C)=H(P_C)-\frac1C\sum_c H(P_{\theta_c})$, i.e. consensus entropy minus the average member entropy. This is the same form as BALD (p.29) with committee members in place of sampled models.
- **Keywords**: $D_{KL}(P_{\theta_c}\|P_C)$, committee average, distance between distributions, larger KL, larger disagreement
- **Definition ↔ trap**: "The KL measure averages how far each member's prediction is from the committee average." ↔ "The KL measure computes how far the committee average is from the uniform distribution."
- 한 줄: 각 member가 평균 의견에서 얼마나 떨어졌나를 평균 내. 클수록 의견이 갈린 거야.

#### Diversity Sampling (p.20)
- **Problem**: (보충) If we take the top-$b$ uncertain samples, many of them can be near-duplicates of each other.
- **Core idea**: "Select representative samples that cover the data distribution." "Avoid selecting redundant samples / Cover different regions of the feature space / Improve generalization".
- **vs. previous / key difference**: Uncertainty asks how unsure the model is about **one** sample. Diversity looks at the **selected set** and the data distribution.
- **Keywords**: representative samples, cover the data distribution, redundant samples, feature space, generalization
- **Definition ↔ trap**: "Diversity sampling selects representative samples that cover different regions of the feature space." ↔ "Diversity sampling selects the samples closest to the current decision boundary."
- 한 줄: data 분포를 고루 덮는 대표 sample을 골라. 비슷한 것끼리 중복해서 뽑지 마.

#### Expected Model Change (p.21)
- **Problem**: A sample is worth labeling if its label would actually change the model.
- **Core idea**: "Select samples expected to change the model the most after labeling." "Large parameter update / Large loss reduction / High training impact".
- **vs. previous / key difference**: It scores the effect on **training**, not the uncertainty of the **prediction**. (보충) The label is unknown before annotation, so the change has to be estimated as an expectation over possible labels; this is why p.23 lists "Expected model update estimation" as a cost.
- **Keywords**: change the model the most, parameter update, loss reduction, training impact
- **Definition ↔ trap**: "Expected model change selects samples expected to change the model the most after labeling." ↔ "Expected model change selects samples expected to change the model the least, to keep training stable."
- 한 줄: label을 달면 모델이 제일 많이 바뀔 것 같은 sample을 골라.

#### Hybrid Strategy (p.22)
- **Problem**: Each single criterion misses something.
- **Core idea**: "Combine multiple criteria for better sample selection." "Uncertain and representative / Informative and diverse / Most modern active learning methods".
- **vs. previous / key difference**: Uncertainty, diversity, and expected model change each optimize one criterion; hybrid methods combine them.
- **Keywords**: combine multiple criteria, uncertain and representative, informative and diverse, most modern methods
- **Definition ↔ trap**: "Most modern active learning methods combine multiple criteria, such as uncertainty and representativeness." ↔ "Most modern active learning methods rely on a single criterion."
- 한 줄: uncertainty + diversity처럼 기준 여러 개를 섞어. 요즘 방법 대부분이 이래.

#### Limitations of classic query strategies (p.23)
- **Problem**: The strategies above are designed by hand.
- **Core idea**: "Hand-crafted acquisition functions: Entropy, Margin, Diversity, … / No single strategy works best for all tasks / Difficult to adapt across datasets". "Computationally expensive: Committee models / Pairwise similarity computation / Expected model update estimation / Retraining after every acquisition round". "Separate objectives: Uncertainty / Diversity / Expected model change". Question: "Can we learn the acquisition function directly using deep neural networks?"
- **vs. previous / key difference**: It motivates Part 3 (Deep Active Learning) and the next lecture. (보충) Each cost matches a strategy: committee models → QBC, pairwise similarity → diversity, expected model update → expected model change.
- **Keywords**: hand-crafted, no single best strategy, computationally expensive, retraining after every round, separate objectives, learn the acquisition function
- **Definition ↔ trap**: "No single hand-crafted strategy works best for all tasks." ↔ "Entropy sampling works best for all tasks, so other strategies are unnecessary."
- 한 줄: 손으로 만든 점수는 task마다 맞는 게 다르고, 비싸고, 목표가 따로 놀아 → acquisition을 DNN으로 직접 배울 수 없을까?

#### Aleatoric vs epistemic uncertainty (p.25)
- **Problem**: Not every kind of uncertainty is worth paying for with a label.
- **Core idea**: "Aleatoric Uncertainty: Uncertainty caused by data noise" (Sensor noise, Occlusion, Motion blur, Intrinsic ambiguity) — "Cannot be reduced by collecting more data". "Epistemic Uncertainty: Uncertainty caused by limited model knowledge" ("Model has not seen similar examples", "Large uncertainty in model parameters") — "Can be reduced with more labeled data". "Active Learning mainly targets Epistemic Uncertainty."
- **vs. previous / key difference**: (보충) LC, margin, and entropy score one softmax output, so they mix both kinds. Ensembles, MC Dropout, and BALD try to isolate the epistemic part.
- **Keywords**: aleatoric, data noise, sensor noise, occlusion, motion blur, intrinsic ambiguity, epistemic, limited model knowledge, model parameters, reducible with more labeled data
- **Definition ↔ trap**: "Epistemic uncertainty is caused by limited model knowledge and can be reduced with more labeled data." ↔ "Aleatoric uncertainty is caused by limited model knowledge and can be reduced with more labeled data."
- 한 줄: aleatoric = data 자체 noise라 label을 더 모아도 안 줄어. epistemic = 모델이 몰라서라 label을 더 모으면 줄어. AL은 epistemic을 노려.

#### Ensemble-based Estimation (p.26)
- **Problem**: We need a way to measure epistemic uncertainty of a model.
- **Core idea**: "Train multiple models independently. If they disagree, → the sample is likely informative." "EX) AdaBoost, Bootstrapping, Random forests". "Problems: Need multiple networks / High training cost / High inference cost".
- **vs. previous / key difference**: The same idea as QBC (disagreement of a committee), but with deep networks every member is a full network, so it is expensive.
- **Keywords**: multiple models, trained independently, disagreement, AdaBoost, bootstrapping, random forests, high training cost, high inference cost
- **Definition ↔ trap**: "Ensemble-based estimation needs multiple networks, with high training and inference cost." ↔ "Ensemble-based estimation needs only a single network, so it is cheap."
- 한 줄: 독립적으로 학습한 모델 여러 개가 엇갈리면 informative. 단 network가 여러 개라 학습·추론 둘 다 비싸.

#### MC Dropout (Gal & Ghahramani, ICML 2016 ← slide엔 "Gal et al., ICML 2016", p.27)
- **Problem**: A real ensemble of networks is too expensive (p.26).
- **Core idea**: "Instead of training multiple networks, apply dropout during inference." "Different dropout masks ≈ Different models". "Advantages: Single network / Low memory / Good approximation to Bayesian inference". "MC Dropout performs multiple stochastic forward passes with different dropout masks, approximating an ensemble of neural networks. The variance of their predictions is used as an estimate of epistemic uncertainty."
- **vs. previous / key difference**: Normal dropout is used only in training and turned off at test time. MC Dropout keeps it on at inference and runs several passes. Compared with an ensemble, it needs one trained network instead of many.
- **Keywords**: dropout during inference, different dropout masks, stochastic forward passes, approximate ensemble, single network, low memory, Bayesian inference, variance of predictions, epistemic uncertainty
- **Definition ↔ trap**: "MC Dropout applies dropout during inference and runs multiple stochastic forward passes." ↔ "MC Dropout applies dropout only during training and trains multiple networks."
- 한 줄: test 때도 dropout을 켜 두고 여러 번 forward하면, mask마다 다른 모델처럼 행동해서 싼 ensemble이 돼.

#### DBAL: Deep Bayesian Active Learning (Gal, Islam & Ghahramani, ICML 2017, p.28, 32)
- **Problem**: "Goal: We want to find 'samples that the model is truly unsure about.'" (p.28)
- **Core idea**: "Approximate Bayesian inference using MC Dropout / Estimate epistemic uncertainty by running multiple forward passes with different dropout masks / Query samples with the highest uncertainty". Pipeline: "Train a classifier with dropout → Perform multiple stochastic forward passes → Estimate predictive uncertainty (BALD) → Select the most informative unlabeled samples → Query labels and retrain" (p.28). Observation (p.32): "MC Dropout consistently outperforms random sampling. / Bayesian uncertainty leads to better sample selection." "More informative samples → Higher accuracy with the same labeling budget". Figure: MNIST test accuracy vs number of acquired images, curves BALD, Var Ratios, Max Entropy, MBR, Random.
- **vs. previous / key difference**: Classic strategies (Part 2) score one deterministic model. DBAL gets a Bayesian approximation of a deep image classifier from MC Dropout and picks samples by BALD, which targets epistemic uncertainty.
- **Keywords**: Bayesian inference, MC Dropout, epistemic uncertainty, multiple forward passes, BALD, query labels and retrain, outperforms random sampling, same labeling budget
- **Definition ↔ trap**: "DBAL approximates Bayesian inference with MC Dropout and selects samples by BALD." ↔ "DBAL trains an ensemble of independent networks and selects samples at random."
- 한 줄: MC Dropout으로 deep model의 Bayesian 불확실성을 근사하고, BALD로 "진짜 모르는" sample을 골라 사람에게 물어.

#### BALD acquisition function (p.29–31)
- **Problem**: A sample can look uncertain because the data is noisy (aleatoric) or because the model lacks knowledge (epistemic). Only the second is worth a label (p.25).
- **Core idea**: "BALD measures the mutual information between the label y of sample x and the model parameters θ." $\mathrm{BALD}(x)=I(y,\theta\mid x,\mathcal D)=\mathcal H[p(y|x,\mathcal D)]-\mathbb E_{p(\theta|\mathcal D)}\big[\mathcal H[p(y|x,\theta)]\big]\approx\mathcal H[\bar p(y|x)]-\frac1T\sum_{t=1}^{T}\mathcal H[p_t(y|x)]$. "BALD = Entropy of mean prediction − Mean entropy of predictions". First term: "How uncertain is the average of all models?" Second term: "How uncertain is each model individually?" (p.29). Case 1, aleatoric (blurred image): "All models make similar predictions and are equally uncertain." → "BALD(x) ≈ High − High ≈ 0 (Small)" → "Labeling this sample is unlikely to significantly improve the model." (p.30). Case 2, epistemic: "Different models make different predictions, while each model is individually confident." → "BALD(x) ≈ High − Low = Large" → "Labeling this sample is expected to provide the greatest improvement to the model." (p.31). "BALD measures how much the models disagree with each other." (p.32)
- **vs. previous / key difference**: (보충) Only the entropy of the **averaged** prediction equals the first term: QBC's consensus entropy, or entropy on the MC-Dropout-averaged output ("Max Entropy" in the p.32 graph). It is "High" in both cases (p.30–31), so it cannot separate them. The entropy of a **single** sampled model is different: it is high in case 1 but **low** in case 2, because each model is individually confident. BALD subtracts the second term, the part each model is uncertain about by itself. (보충) BALD was originally proposed by Houlsby et al., "Bayesian Active Learning for Classification and Preference Learning", arXiv 2011; the slide gives no cite.
- **Keywords**: mutual information, $y$ and $\theta$, entropy of mean prediction, mean entropy of predictions, $T$ samples, case 1 aleatoric ≈ 0, case 2 epistemic large
- **Definition ↔ trap**: "BALD = entropy of the mean prediction − mean entropy of the predictions." ↔ "BALD = mean entropy of the predictions − entropy of the mean prediction."
- 한 줄: "평균 예측의 entropy − 각 예측 entropy의 평균". 모델들이 각자는 확신하는데 서로 다를 때만 커서, epistemic만 골라.

#### Beyond MC Dropout: efficient ensemble approximations (p.33–35)
- **Problem**: "Naïve ensembles provide the most reliable uncertainty estimates. However, training many independent networks is computationally expensive." (p.33)
- **Core idea**: "Snapshot Ensemble: Save multiple checkpoints from one training run using a cyclic learning rate. Different local minima act as an implicit ensemble." "Diversity Encouraging Ensemble (DEE): Initialize multiple models from a shared backbone. Encourage prediction diversity with dropout." "Multi-head / Split-head Network: Share one feature extractor. Use multiple prediction heads as lightweight ensemble members." (p.34; figure: each gives an "Ensemble Prediction (average / vote)"). Takeaway (p.35): "Accuracy: Naïve Ensemble > Efficient Approximations", "Efficiency: Efficient Approximations > Naïve Ensemble", "MC Dropout remains one of the best trade-offs between uncertainty quality and computational cost."
- **vs. previous / key difference**: All three try to get ensemble disagreement without training N networks from scratch. Naive ensemble = N separate trainings; snapshot = one run, many checkpoints; DEE = one pretrained backbone, many fine-tuned models with dropout; multi-head = one backbone, many heads. (보충) Snapshot Ensembles = Huang et al., ICLR 2017; the slide gives no cite for any of the three.
- **Keywords**: naïve ensemble, snapshot ensemble, cyclic learning rate, checkpoints, local minima, implicit ensemble, DEE, shared backbone, dropout, multi-head, split-head, shared feature extractor, accuracy vs efficiency, trade-off
- **Definition ↔ trap**: "Naïve ensembles are more accurate, efficient approximations are more efficient, and MC Dropout is one of the best trade-offs." ↔ "Efficient approximations are both more accurate and more efficient than naïve ensembles."
- 한 줄: N개를 따로 학습하면 제일 정확하지만 비싸. snapshot(한 번 학습에서 checkpoint 여러 개), DEE(공유 backbone + dropout), multi-head(몸통 하나 + head 여러 개)로 싸게 흉내 내. MC Dropout이 여전히 좋은 절충이야.

### Must-know definitions & distinctions
- **Active learning**: select the most informative unlabeled samples, get human labels for them, retrain, and repeat, to "Maximize model improvement with minimum annotation cost" (p.4–5).
- **Labeling budget $B$ vs batch size $b$**: "the maximum number of samples to label" vs "Batch size" (p.6). (보충) In the loop, $b$ is read as the number of samples queried per round, so there are about $B/b$ rounds.
- **Acquisition function $U(\mathbf x)$**: "Assigns an informativeness score to each unlabeled sample" (p.7); "Scoring function for active learning selection" (p.6).
- **Sampling strategy = query strategy**: "The process of identifying the most valuable examples to label next" (p.7).
- **Uncertainty sampling**: "Label the samples that the current model is least confident about"; "Samples near the decision boundary often provide the greatest learning benefit" (p.9).
- **Least confidence vs margin vs entropy**: top-1 only, $1-P(\hat y|x)$, larger = first / top two, $P(\hat y_1|x)-P(\hat y_2|x)$, **smaller** = first / entire distribution, $-\sum_y P\log P$, larger = first (p.11–13).
- **Query-by-committee (QBC)**: "measure uncertainty by disagreement among multiple models"; "Select samples with the largest disagreement" (p.14).
- **Voter vs consensus entropy vs KL**: "Final class labels only" / "Full probability distributions" / "Distance between distributions" (p.19).
- **$V(y)$, $C$, $P_C$**: votes for class $y$, number of committee members, average probability over all members (p.16–17).
- **Diversity sampling**: "Select representative samples that cover the data distribution"; "Avoid selecting redundant samples" (p.20).
- **Expected model change**: "Select samples expected to change the model the most after labeling" — large parameter update, large loss reduction (p.21).
- **Hybrid strategy**: "Combine multiple criteria", e.g. "Uncertain and representative"; "Most modern active learning methods" (p.22).
- **Three limitations**: hand-crafted (no single best strategy), computationally expensive, separate objectives (p.23).
- **Aleatoric vs epistemic**: "caused by data noise", "Cannot be reduced by collecting more data" vs "caused by limited model knowledge", "Can be reduced with more labeled data"; "Active Learning mainly targets Epistemic Uncertainty" (p.25).
- **Ensemble-based estimation**: models trained independently; disagreement → informative; needs multiple networks, high training and inference cost (p.26).
- **MC Dropout**: dropout during **inference**, multiple stochastic forward passes, "Different dropout masks ≈ Different models", single network (p.27).
- **DBAL pipeline**: train with dropout → multiple stochastic forward passes → BALD → select → query labels and retrain (p.28).
- **BALD**: mutual information between $y$ and $\theta$ = "Entropy of mean prediction − Mean entropy of predictions" (p.29).
- **BALD case 1 vs case 2**: aleatoric, all models equally uncertain → High − High ≈ 0 / epistemic, models disagree but each confident → High − Low = Large (p.30–31).
- **Naïve ensemble vs efficient approximations**: more accurate vs more efficient; MC Dropout = "one of the best trade-offs" (p.33–35).
- **Snapshot vs DEE vs multi-head**: one run with cyclic LR, checkpoints at different local minima / models initialized from a shared backbone, diversity with dropout / one shared feature extractor, multiple heads (p.34).

---

<a id="11"></a>

## 11. Active Learning II

### Core ideas

#### Bayesian Neural Network: Bayes by Backprop — key idea (Blundell et al., ICML 2015, p.4–5)
- **Problem**: (보충, L10 이어서) A normal network has one fixed value per weight, so it cannot say how unsure it is about its own parameters. MC Dropout (L10 p.27) only approximates this with dropout masks.
- **Core idea**: "Measures weight uncertainty in neural networks directly." / "Learn a distribution over network weights, instead of a single deterministic weight." / "Approximate the Bayesian posterior using variational inference." $w\sim q(w|\theta),\ \theta=(\mu,\sigma)$; "Bayesian NNs can be viewed as learning the mean and variance of the weights." Figure 1: "Left: each weight has a fixed value, as provided by classical backpropagation. Right: each weight is assigned a distribution, as provided by Bayes by Backprop." (p.4–5, p.4와 p.5는 같은 슬라이드)
- **vs. previous / key difference**: The uncertainty lives in the **parameter space** (each weight has a mean and a variance), not in dropout masks or in a committee of separately trained networks (L10 p.14, 26–27).
- **Keywords**: weight uncertainty, distribution over network weights, single deterministic weight, Bayesian posterior, variational inference, $q(w|\theta)$, $\theta=(\mu,\sigma)$, mean and variance of the weights
- **Definition ↔ trap**: "Bayes by Backprop learns a distribution over network weights instead of a single deterministic weight." ↔ "Bayes by Backprop learns a single deterministic weight and adds noise only to the input."
- 한 줄: weight 하나하나를 숫자 하나가 아니라 **분포(평균 μ, 표준편차 σ)**로 배워. 이 분포의 퍼짐이 곧 "모델이 자기 parameter를 얼마나 모르나"야.

#### Bayes by Backprop — training objective (p.6)
- **Problem**: The true posterior $p(w|\mathcal D)$ ("Updated distribution over the weights after observing the data", "The target distribution we want to estimate") cannot be computed directly, because the evidence $p(\mathcal D)$ is a normalization term over all weights. (보충: 왜 직접 못 구하나는 해석)
- **Core idea**: "Learn the weight distribution by minimizing" $\mathcal L(\theta)=\mathrm{KL}[q(w|\theta)\,\|\,p(w|\mathcal D)]$ (the boxed term = "true posterior") $=\int q(w|\theta)\log\frac{q(w|\theta)}{p(w)p(\mathcal D|w)}dw=\mathrm{KL}[q(w|\theta)\|p(w)]-\mathbb E_{q(w|\theta)}[\log p(\mathcal D|w)]\approx\log q(w|\theta)-\log p(w)p(\mathcal D|w)$, "monte carlo sampling; $q(w|\theta)$ & $p(w)$ are close." Terms (p.6 box): $p(w)$ Prior "Prior belief about the network weights", "Before observing any training data"; $p(D|w)$ Likelihood "Probability of the observed data given the weights", "Measures how well the weights explain the training data"; $p(w|D)$ Posterior; $p(D)$ Evidence "Normalization term", "Ensures the posterior is a valid probability distribution".
- **vs. previous / key difference**: (보충) The two terms pull in opposite directions: the KL-to-prior term keeps $q$ close to the prior (a regularizer), and the likelihood term makes the sampled weights explain the data (a fitting term, like the usual cross-entropy).
- **Keywords**: KL divergence, true posterior, prior, likelihood, evidence, normalization constant, KL[q‖prior] − E[log likelihood], Monte Carlo sampling, reparameterization trick
- **Definition ↔ trap**: "The objective is the KL divergence between $q(w|\theta)$ and the true posterior $p(w|\mathcal D)$, which equals KL to the prior minus the expected log-likelihood." ↔ "The objective is the KL divergence between $q(w|\theta)$ and the prior only, so the data likelihood is not used."
- 한 줄: 진짜 posterior와 내 분포 $q$의 KL을 줄여. 풀면 "prior에서 너무 멀어지지 마(KL)" + "data는 잘 설명해(log likelihood)" 두 항이 돼.

#### Bayes by Backprop — reparameterization and the 6-step process (p.6–7)
- **Problem**: Weights are sampled during optimization, and we need gradients with respect to the distribution parameters through that sampling ("Sample weights during optimization (reparameterization trick)", p.6).
- **Core idea**: "1. Sample $\epsilon\sim\mathcal N(0,I)$ / 2. Let $w=\mu+\log(1+\exp(\rho))\circ\epsilon$ / 3. Let $\theta=(\mu,\rho)$ / 4. Let $f(w,\theta)=\log q(w|\theta)-\log p(w)p(\mathcal D|w)$ / 5. Calculate the gradient of $f(w,\theta)$ w.r.t. to $\mu$ and $\rho$ and then update $\theta$. / 6. Uncertainty is measured by sampling different model weights during inference." The boxed $\log(1+\exp(\rho))$ is annotated "To ensure non-negativity" (p.7).
- **vs. previous / key difference**: The randomness is moved into $\epsilon$, which has no parameters, so $w$ is a deterministic function of $(\mu,\rho)$ and ordinary backprop works. Note the notation change: $\theta=(\mu,\sigma)$ on p.5, $\theta=(\mu,\rho)$ on p.7 with $\sigma=\log(1+\exp\rho)$ (= softplus, 보충 이름).
- **Keywords**: $\epsilon\sim\mathcal N(0,I)$, $w=\mu+\log(1+\exp\rho)\circ\epsilon$, non-negativity, $\theta=(\mu,\rho)$, $f(w,\theta)$, gradient w.r.t. $\mu$ and $\rho$, element-wise product $\circ$
- **Definition ↔ trap**: "$\epsilon$ is sampled from $\mathcal N(0,I)$, and $\log(1+\exp\rho)$ keeps the standard deviation non-negative; the gradient is taken w.r.t. $\mu$ and $\rho$." ↔ "$\epsilon$ is a learnable parameter updated together with $\mu$ and $\rho$."
- 한 줄: 무작위는 $\epsilon$이 다 맡고, $w=\mu+\sigma\epsilon$으로 써서 μ·ρ로 gradient가 흘러. σ는 $\log(1+e^\rho)$라 음수가 안 돼.

#### Bayes by Backprop — inference and MC Dropout vs BBB (p.8–9)
- **Problem**: After training we have a distribution, not one network. How do we turn it into an uncertainty score for active learning?
- **Core idea**: "Sample multiple weight sets from the learned distribution." / "Perform multiple stochastic forward passes." / "Measure epistemic uncertainty from prediction variability." (p.8) "Bayes by Backprop explicitly models uncertainty in network parameters, leading to more principled uncertainty estimation than MC Dropout." Table (p.9): MC Dropout "Sample dropout masks" / "Approximate Bayesian inference" / "Simple and efficient" ↔ Bayes by Backprop "Sample network weights" / "Explicit Bayesian neural network" / "More principled but computationally expensive".
- **vs. previous / key difference**: Same inference pattern as MC Dropout (many stochastic passes, spread = epistemic uncertainty, L10 p.27), but what is sampled differs: dropout masks vs network weights. BBB is more principled but more expensive. (보충) BBB needs two parameters (μ, ρ) per weight, and the KL term must be computed during training.
- **Keywords**: multiple weight sets, multiple stochastic forward passes, epistemic uncertainty, prediction variability, explicit vs approximate, principled vs efficient, sample dropout masks vs sample network weights
- **Definition ↔ trap**: "MC Dropout samples dropout masks and is simple and efficient; Bayes by Backprop samples network weights and is more principled but computationally expensive." ↔ "MC Dropout samples network weights and is an explicit Bayesian neural network; Bayes by Backprop samples dropout masks."
- 한 줄: 추론 때 weight를 여러 번 뽑아 여러 번 forward하고, 예측이 흔들리는 정도를 epistemic uncertainty로 써. MC Dropout보다 원리적이지만 비싸.

#### Learning Loss for Active Learning — key idea, pipeline, results (Yoo & Kweon, CVPR 2019, p.10, 14–15)
- **Problem**: (L10 p.23 이어서) Classic acquisition functions are hand-crafted. "Can we learn the acquisition function directly using deep neural networks?"
- **Core idea**: "Predict the training loss of an unlabeled sample." / "High predicted loss → the sample is likely difficult for the current model." / "Query labels for samples with the highest predicted loss." / "Hard samples are expected to provide larger model improvements." (p.10) Pipeline (p.14): Unlabeled pool → model + loss prediction module → Predicted losses → "Human oracles annotate top-K data points" → Labeled training set. Observation (p.15): "Consistently outperforms random sampling." / "Achieves better performance than entropy-based uncertainty sampling." / "Also surpasses core-set selection across multiple vision tasks." (보충, p.15 그림: 가장 작은 budget(1k)에선 baseline과 차이가 거의 없거나 낮은 곳도 있어. "every budget"으로 바꾼 지문은 F.) (image classification CIFAR-10, object detection PASCAL VOC 2007+2012, human pose estimation MPII). "Learning to predict loss leads to better sample selection than hand-crafted acquisition functions."
- **vs. previous / key difference**: The score is **learned** by a network (predicted loss), not computed by a fixed formula from softmax probabilities (LC, margin, entropy) or from several models (QBC, BALD). (보충) It needs no softmax output, which is why it can be used for detection and pose estimation too.
- **Keywords**: predict the training loss, high predicted loss, difficult sample, top-K, human oracles, random, entropy-based, core-set, hand-crafted acquisition functions
- **Definition ↔ trap**: "Loss prediction queries labels for the unlabeled samples with the highest predicted loss." ↔ "Loss prediction queries labels for the unlabeled samples with the lowest predicted loss, because they are easy to learn."
- 한 줄: label 없는 sample에 대해 "이걸 학습하면 loss가 얼마나 클까"를 예측해. 예측 loss가 큰 top-K(어려운 것)를 사람에게 보내.

#### Loss Prediction Module (p.11)
- **Problem**: The true loss of an unlabeled sample cannot be computed, because it has no label.
- **Core idea**: "Add a lightweight Loss Prediction Network." / "Input: intermediate features from the backbone." / "Output: predicted training loss". Figure: Input → Model → Target prediction, and the Loss prediction module attached under the model → Loss prediction ("(a) A model with a loss prediction module").
- **vs. previous / key difference**: One extra small head on the same model, trained together with the target task. No committee and no repeated stochastic passes (contrast L10 QBC, MC Dropout). (보충) On labeled data the real loss is known, so it is the training target for the module.
- **Keywords**: lightweight, loss prediction network, intermediate features, backbone, predicted training loss, target prediction
- **Definition ↔ trap**: "The loss prediction module takes intermediate features from the backbone and outputs the predicted training loss." ↔ "The loss prediction module takes the raw input image and outputs the class label."
- 한 줄: backbone 중간 feature를 받아 loss 숫자 하나를 내는 작은 head를 붙여.

#### Training the loss prediction module — ranking loss instead of MSE (p.12–13)
- **Problem**: "The absolute training loss changes during optimization." / "Direct regression with MSE is unstable." ($\text{MSE loss}=(l-\hat l)^2$) / "A good learning objective should be independent of the scale changes of the target loss." (p.12)
- **Core idea**: "Learn the relative difficulty between sample pairs." / "Compare two samples" / "Predict which sample has the larger loss." / "Ranking is more stable than predicting the exact loss value." $\mathcal L_{loss}(\mathbf x_i,\mathbf x_j)=\max\big(0,\,-\mathbb 1(l(\mathbf x_i),l(\mathbf x_j))\cdot(\hat l(\mathbf x_i)-\hat l(\mathbf x_j))+\epsilon\big)$, where $\mathbb 1(l_i,l_j)=+1$ if $l_i>l_j$, $-1$ otherwise. "They instead rely on the comparison of sample pairs → Predict which sample is harder, not the exact loss value." (p.13)
- **vs. previous / key difference**: Regression target = exact loss value (scale drifts as training goes on) ↔ ranking target = only the **order** of two losses (unchanged when all losses shrink together). The loss is zero once the predicted gap has the right sign and is at least the margin $\epsilon$.
- **Keywords**: absolute loss changes, MSE unstable, scale changes, relative difficulty, sample pairs, larger loss, ranking, margin $\epsilon$, hinge $\max(0,\cdot)$
- **Definition ↔ trap**: "The module is trained to predict which of two samples has the larger loss, because ranking is more stable than predicting the exact loss value." ↔ "The module is trained with MSE to predict the exact loss value, because the absolute loss stays constant during training."
- 한 줄: loss의 절대 크기는 학습하면서 계속 줄어들어. 그래서 정확한 값 대신 "둘 중 누가 더 어렵나"(순위)만 맞히게 해.

#### VAAL: Variational Adversarial Active Learning — key idea (Sinha, Ebrahimi & Darrell, ICCV 2019, p.16)
- **Problem**: (보충) The methods so far score a sample by the task model's uncertainty or predicted loss. They ask how hard a sample is, not whether the labeled set already covers it.
- **Core idea**: "Learn the data distribution instead of the task uncertainty." / "Learn a latent representation using a β-VAE." / "Train a discriminator to distinguish labeled samples / unlabeled samples." / "Select unlabeled samples that are most different from the labeled set." Acquisition strategy: "Instead of asking 'Which sample is most uncertain?' VAAL asks 'Which sample is least represented by the current labeled set?'" (p.16)
- **vs. previous / key difference**: Uncertainty-based (BBB, MC Dropout, BALD) and loss-based (Learning Loss) selection use the task model's view of a sample. VAAL uses **representativeness**: a discriminator in a learned latent space finds regions the labeled set does not cover (L10 p.20 diversity sampling의 learned version, 보충).
- **Keywords**: data distribution, task uncertainty, latent representation, β-VAE, discriminator, labeled vs unlabeled, most different from the labeled set, least represented
- **Definition ↔ trap**: "VAAL asks which sample is least represented by the current labeled set." ↔ "VAAL asks which sample is most uncertain for the task model."
- 한 줄: "제일 헷갈리는 것" 대신 "지금 labeled set이 제일 덜 덮는 것"을 골라. β-VAE latent space에서 labeled/unlabeled를 구별하는 discriminator로 찾아.

#### VAAL — four steps and losses (p.17–20)
- **Problem**: How to turn "least represented" into a score that can be computed for every unlabeled sample.
- **Core idea**: "① Learn a shared latent space: Encode both labeled and unlabeled data using a β-VAE. Similar samples are mapped to nearby latent features." $\mathcal L_{VAE}=\lambda_1\mathcal L^{rec}_{VAE}+\lambda_2\mathcal L^{adv}_{VAE}$, $\mathcal L^{rec}_{VAE}=\mathbb E[\log p_\theta(\mathbf x^l|\mathbf z^l)]-\beta\mathrm{KL}(q_\phi(\mathbf z^l|\mathbf x^l)\|p(\tilde{\mathbf z}))+\mathbb E[\log p_\theta(\mathbf u|\mathbf z^u)]-\beta\mathrm{KL}(q_\phi(\mathbf z^u|\mathbf u)\|p(\tilde{\mathbf z}))$, $\mathcal L^{adv}_{VAE}=-\mathbb E[\log D(q_\phi(\mathbf z^l|\mathbf x^l))]-\mathbb E[\log D(q_\phi(\mathbf z^u|\mathbf u))]$ (p.17). "② Train a discriminator: Input: latent feature z. Predict whether the feature comes from labeled set / unlabeled pool." $\mathcal L_D=-\mathbb E[\log D(q_\phi(\mathbf z^l|\mathbf x^l))]-\mathbb E[\log(1-D(q_\phi(\mathbf z^u|\mathbf u)))]$ (p.18). "③ Select informative samples: Samples classified as unlabeled are poorly represented. Query these samples for annotation." (p.19) "④ Update the labeled set: Add newly labeled samples. Retrain the task learner." (p.20) "Representative samples are selected by distribution coverage, not prediction uncertainty." (p.20)
- **vs. previous / key difference**: (보충, 식 해석) $\mathcal L_D$ trains $D$ to output 1 for labeled and 0 for unlabeled latents. $\mathcal L^{adv}_{VAE}$ trains the encoder so that **both** look "labeled" to $D$ (fool the discriminator), so only the unlabeled samples that still cannot be made to look labeled keep a low $D$ score, and those are queried. The task learner is a separate network, trained only on the labeled set (figure: Task learner ← $(x_L, y_L)$).
- **Keywords**: shared latent space, β-VAE, reconstruction, KL to prior $p(\tilde{\mathbf z})$, $\mathcal L_{VAE}=\lambda_1\mathcal L^{rec}+\lambda_2\mathcal L^{adv}$, discriminator $D$, $\mathcal L_D$, classified as unlabeled, poorly represented, oracle, budget, retrain the task learner, distribution coverage
- **Definition ↔ trap**: "Samples that the discriminator classifies as unlabeled are poorly represented and are queried for annotation." ↔ "Samples that the discriminator classifies as labeled are queried, because they are most similar to the labeled set."
- 한 줄: ① β-VAE로 labeled+unlabeled를 같은 latent space에 → ② D가 labeled/unlabeled 구별 → ③ D가 "unlabeled"라고 보는 것 query → ④ labeled set에 넣고 task learner 다시 학습.

#### VAAL — observation, why, takeaway (p.21–22)
- **Problem**: Does selecting by distribution coverage actually beat uncertainty-based selection?
- **Core idea**: Observation (p.21): "VAAL consistently outperforms uncertainty-based methods (MC Dropout, DBAL)." / "Particularly effective when the labeling budget is small." / "Works consistently across CIFAR-10, CIFAR-100, Caltech-256, and ImageNet." Why (p.22): "Selects underrepresented samples rather than merely uncertain ones." / "Does not rely on prediction confidence or calibrated probabilities." / "Learns the overall data distribution in the latent space." Takeaway: "Distribution-aware acquisition can be more effective than uncertainty-based sampling, especially in the early stages of active learning."
- **vs. previous / key difference**: Uncertainty scores need a model whose probabilities can be trusted (calibrated). VAAL's score comes from $D$ on the latent space, so it does not depend on the task model's confidence. The takeaway is hedged ("can be", "especially in the early stages").
- **Keywords**: outperforms MC Dropout and DBAL, small labeling budget, underrepresented, calibrated probabilities, overall data distribution, distribution-aware acquisition, early stages
- **Definition ↔ trap**: "Distribution-aware acquisition can be more effective than uncertainty-based sampling, especially in the early stages of active learning." ↔ "Distribution-aware acquisition is always more effective than uncertainty-based sampling, especially in the late stages when the labeled set is large."
- 한 줄: VAAL은 MC Dropout·DBAL을 이겼고, 특히 label이 적은 초기에 좋아. 모델 확률(calibration)에 기대지 않아서야.

#### MAL: Minimax Active Learning — key idea (Ebrahimi et al., 2021, p.23, 27)
- **Problem**: (보충) VAAL uses representativeness only; uncertainty methods use uncertainty only. Each alone misses what the other sees.
- **Core idea**: "Extend VAAL by combining representativeness and uncertainty." / "Select samples that are both underrepresented and highly uncertain." / "Select samples that are uncertain for the classifier, and underrepresented in the labeled set." (p.23) Sample selection: "Query samples that are High entropy (uncertain) / Likely unlabeled / underrepresented" → "Representative + Informative Samples" (p.27).
- **vs. previous / key difference**: VAAL = representativeness only (discriminator). MAL adds the classifier's entropy, so a sample must pass **both** tests. It is a hybrid strategy (L10 p.22 "Uncertain and representative") with learned scores.
- **Keywords**: extend VAAL, representativeness + uncertainty, underrepresented, highly uncertain, high entropy, likely unlabeled, representative + informative
- **Definition ↔ trap**: "MAL selects samples that are both uncertain for the classifier and underrepresented in the labeled set." ↔ "MAL selects samples that are either uncertain or underrepresented, using only the discriminator score."
- 한 줄: VAAL(덜 대표된 것)에 uncertainty(entropy 높은 것)를 더해, 둘 다 해당하는 sample을 골라.

#### MAL — components F, C, D (p.24–26)
- **Problem**: Which networks are needed to compute both scores on one shared representation?
- **Core idea**: "Feature Encoder F: Learn a shared latent space for labeled and unlabeled data. Reduce the distribution gap between the two domains." (p.24) "Classifier C: Maximize prediction entropy on unlabeled samples. Identify informative (uncertain) samples." (p.25) "Discriminator D: Distinguish labeled from unlabeled features. Measure sample representativeness." (p.26) Figure: Labeled/Unlabeled data → Feature Encoder F → Normalized → C (Softmax → p → $L_{CE}$, $L_{Ent}$) and D ($L_{BCE}$) → "High Entropy & Unlabeled" → Oracle → labeled data.
- **vs. previous / key difference**: In VAAL the latent space comes from a separate β-VAE and the task learner is a separate network. In MAL, one encoder F feeds both the classifier C and the discriminator D. (보충, 그림 해석)
- **Keywords**: feature encoder F, shared latent space, distribution gap, classifier C, maximize entropy, discriminator D, representativeness, normalized features, $L_{CE}$, $L_{Ent}$, $L_{BCE}$
- **Definition ↔ trap**: "The classifier C maximizes prediction entropy on unlabeled samples, and the discriminator D distinguishes labeled from unlabeled features." ↔ "The discriminator D maximizes prediction entropy, and the classifier C distinguishes labeled from unlabeled features."
- 한 줄: F = 공유 feature, C = entropy(uncertainty) 담당, D = labeled/unlabeled 구별(representativeness) 담당.

#### MAL — minimax optimization (p.28–29)
- **Problem**: How should F and C be trained on unlabeled data, which has no labels?
- **Core idea**: "Step 1. Supervised Training: (1) First F and C are trained on labeled samples by a simple cross entropy loss to achieve good classification results," $\mathcal L_{CE}=-\mathbb E_{(\mathbf x^l,y)\sim\mathcal X}\sum_{k=1}^{K}\mathbb 1[k=y]\log\Big(\sigma\big(\tfrac1T\tfrac{\mathbf W^\top F(\mathbf x^l)}{\|F(\mathbf x^l)\|}\big)\Big)$. "Step 2. Minimax Training on Unlabeled Data: (2) When training on the unlabeled examples, MAL relies on a minimax game setup" $\mathcal L_{Ent}=-\sum_{k=1}^{K}p(y=k|\mathbf u)\log p(y=k|\mathbf u)$, $\theta^*_F,\theta^*_C=\min_F\max_C\mathcal L_{Ent}$, $\theta_F\leftarrow\theta_F-\alpha_1\nabla\mathcal L_{Ent}$, $\theta_C\leftarrow\theta_C+\alpha_2\nabla\mathcal L_{Ent}$ (p.28). Roles (p.29): F "Minimize entropy", "Learn compact and discriminative feature representations.", "Pull similar samples together."; C "Maximize entropy", "Produce uncertain predictions on unlabeled samples.", "Reveal informative regions."
- **vs. previous / key difference**: Same entropy, opposite goals: F does gradient **descent** on $\mathcal L_{Ent}$, C does gradient **ascent**. (보충) $\mathbf W$ = classifier weights, $T$ = temperature; the feature is L2-normalized, so the logit is a scaled cosine similarity (figure의 "Normalized" 블록). VAAL's minimax is between the VAE and D; MAL's entropy minimax is between F and C.
- **Keywords**: supervised CE on labeled, temperature $T$, normalized feature, $\mathbf W^\top F(\mathbf x)/\|F(\mathbf x)\|$, entropy $\mathcal L_{Ent}$, $\min_F\max_C$, gradient descent for F, gradient ascent for C, compact and discriminative, reveal informative regions
- **Definition ↔ trap**: "In MAL's minimax game, the feature encoder F minimizes the entropy and the classifier C maximizes it." ↔ "In MAL's minimax game, F maximizes the entropy and C minimizes it."
- 한 줄: labeled엔 그냥 CE. unlabeled엔 같은 entropy를 F는 줄이고(뭉치게) C는 키워(헷갈리는 곳 드러내기). update 부호가 −/+로 달라.

#### MAL — sampling strategy and results (p.30–31)
- **Problem**: How to combine the two learned signals into one selection rule.
- **Core idea**: "Sampling strategy in MAL considers both diversity and uncertainty: Diversity: the score of D indicates how similar a sample is to previously seen examples. A score closer to 0 is better to select unfamiliar data points. Uncertainty: use the entropy obtained by C. A higher entropy score indicates that the model cannot make a confident prediction yet." (p.30) Results (p.31): "MAL consistently achieves the best accuracy across all labeling budgets." / "Largest improvements are observed in the low-label regime (5–10%)." / "Combining uncertainty and representativeness is more effective than using either criterion alone." (ablation: SSL-Div-Unc (MAL-ours) best). "Jointly optimizing uncertainty and representativeness leads to more informative sample selection and better label efficiency."
- **vs. previous / key difference**: VAAL: low D score only. MAL: low D score (unfamiliar) **and** high entropy (uncertain). Note the slide calls the D-based criterion "Diversity" on p.30 and "representativeness" on p.23–26.
- **Keywords**: diversity = D score, closer to 0, unfamiliar data points, uncertainty = entropy of C, higher entropy, best accuracy across all budgets, low-label regime 5–10%, either criterion alone, label efficiency
- **Definition ↔ trap**: "A D score closer to 0 and a higher entropy from C indicate a sample worth querying." ↔ "A D score closer to 1 and a lower entropy from C indicate a sample worth querying."
- 한 줄: D 점수가 0에 가깝고(낯선 것) C의 entropy가 높은(헷갈리는 것) sample을 골라. 둘을 같이 쓰는 게 하나만 쓰는 것보다 나아.

#### Design principles of modern active learning (p.32)
- **Problem**: L10–L11 showed many acquisition criteria. What should a selection rule look at?
- **Core idea**: "✔ Uncertainty: Which samples is the model least confident about?" / "✔ Representativeness: Which samples best cover the unlabeled distribution?" / "✔ Learning Impact: Which samples will improve the model the most?" Takeaway: "Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic."
- **vs. previous / key difference**: (보충, 매핑은 정리) Uncertainty ↔ LC/margin/entropy, QBC, MC Dropout/BALD, BBB, MAL's C entropy. Representativeness ↔ diversity sampling (L10 p.20), VAAL, MAL's D. Learning impact ↔ expected model change (L10 p.21), loss prediction ("Hard samples are expected to provide larger model improvements", p.10). MAL combines the first two.
- **Keywords**: uncertainty, representativeness, learning impact, least confident, cover the unlabeled distribution, improve the model the most, multiple acquisition criteria, single heuristic
- **Definition ↔ trap**: "Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic." ↔ "Modern active learning relies on a single best heuristic, usually uncertainty."
- 한 줄: 요즘 AL은 uncertainty · representativeness · learning impact를 섞어 써. 기준 하나에 기대지 않아.

### Must-know definitions & distinctions
- **Bayes by Backprop (BBB)**: "Learn a distribution over network weights, instead of a single deterministic weight"; "Approximate the Bayesian posterior using variational inference"; $w\sim q(w|\theta)$, $\theta=(\mu,\sigma)$ (p.4–5).
- **Prior / likelihood / posterior / evidence**: $p(w)$ "Prior belief about the network weights", before data / $p(D|w)$ "Probability of the observed data given the weights" / $p(w|D)$ "Updated distribution over the weights after observing the data", "The target distribution we want to estimate" / $p(D)$ "Normalization term" (p.6).
- **BBB objective**: $\mathrm{KL}[q(w|\theta)\|p(w|\mathcal D)]=\mathrm{KL}[q(w|\theta)\|p(w)]-\mathbb E_{q(w|\theta)}[\log p(\mathcal D|w)]$ (p.6).
- **Reparameterization**: $\epsilon\sim\mathcal N(0,I)$, $w=\mu+\log(1+\exp\rho)\circ\epsilon$, $\theta=(\mu,\rho)$, gradient w.r.t. $\mu$ and $\rho$; $\log(1+\exp\rho)$ "To ensure non-negativity" (p.7).
- **BBB inference**: multiple weight sets → multiple stochastic forward passes → epistemic uncertainty from prediction variability (p.8).
- **MC Dropout vs BBB**: dropout masks / approximate / simple and efficient ↔ network weights / explicit BNN / more principled but computationally expensive (p.9).
- **Learning loss (loss prediction)**: predict the training loss of an unlabeled sample; query the highest predicted loss; hard samples are *expected to* provide larger model improvements (hedged, p.10); top-K annotated by human oracles (p.14).
- **Loss prediction module**: lightweight; input = intermediate features from the backbone; output = predicted training loss (p.11).
- **Why not MSE**: absolute loss changes during optimization → MSE unstable → objective must be independent of the scale (p.12).
- **Ranking loss**: $\max(0,-\mathbb 1(l_i,l_j)(\hat l_i-\hat l_j)+\epsilon)$, $\mathbb 1=+1$ if $l_i>l_j$ else $-1$; predict which sample is harder (p.13).
- **Learning loss results**: beats random, entropy-based, core-set; "better sample selection than hand-crafted acquisition functions" (p.15).
- **VAAL**: learn the data distribution, not task uncertainty; β-VAE latent; discriminator labeled vs unlabeled; "least represented by the current labeled set" (p.16).
- **VAAL selection**: samples classified as **unlabeled** are poorly represented → query (p.19); "distribution coverage, not prediction uncertainty" (p.20).
- **VAAL why**: underrepresented, not merely uncertain; no reliance on confidence or calibrated probabilities (p.22); particularly effective when the labeling budget is small (p.21); takeaway hedged: "can be more effective … especially in the early stages" (p.22).
- **MAL**: extend VAAL; uncertain for the classifier **and** underrepresented in the labeled set (p.23).
- **MAL F / C / D**: shared latent space, reduce distribution gap / maximize entropy on unlabeled, identify uncertain samples / distinguish labeled vs unlabeled, measure representativeness (p.24–26).
- **MAL minimax**: Step 1 CE on labeled (F, C); Step 2 $\min_F\max_C\mathcal L_{Ent}$, F descent, C ascent (p.28); F minimizes (compact, pull together), C maximizes (reveal informative regions) (p.29).
- **MAL sampling**: D score closer to 0 → unfamiliar; higher entropy → not confident (p.30); best across all budgets, biggest gain at 5–10% (p.31).
- **Design principles**: Uncertainty / Representativeness / Learning Impact; combine multiple criteria (p.32).

---

<a id="12"></a>

## 12. Masked Autoencoders

### Core ideas

#### Self-supervised learning: pre-train without labels, scalable (p.4–5)
- **Problem**: Labels are expensive, so a model trained only on labeled data cannot use the huge amount of unlabeled data. In vision, it was not yet clear which self-supervised method scales like BERT and GPT-3 did in language (p.5: "Language" box with BERT and GPT-3 ↔ "Vision" box with a question mark).
- **Core idea**: "Pre-train representations without labels for downstream tasks" (p.4: unsupervised pre-training → image classification, object detection and segmentation, human understanding). "Scalable: use unlimited data to train unlimited-sized models" / "Tremendously successful in NLP" (p.5).
- **vs. previous / key difference**: (L08–L11 이어서) Weakly-supervised learning uses cheaper labels and active learning picks which samples to label, but both still need human labels. Here the target comes from the data itself, so no label is needed in pre-training at all.
- **Keywords**: pre-train, without labels, downstream tasks, scalable, unlimited data, unlimited-sized models, NLP (BERT, GPT-3)
- **Definition ↔ trap**: "Self-supervised learning pre-trains representations without labels for downstream tasks, and it is scalable because it can use unlimited data." ↔ "Self-supervised learning needs a small labeled set during pre-training, so its scalability is limited by the labeling budget."
- 한 줄: label 없이 data만으로 미리 학습(pre-train)해 두고 downstream task에 가져다 써. label이 필요 없으니 data와 model을 계속 키울 수 있어(scalable).

#### Two families of SSL: Contrastive / Siamese vs Reconstructive / Auto-Encoding (p.6)
- **Problem**: There are two main ways to make a training signal from unlabeled images.
- **Core idea**: "Contrastive / Siamese": make two views $x'$, $x''$ of the same image $x$ and pass them through two encoders (p.34 labels them "weight sharing"), then compare the outputs [Chen et al., ICML 2020 = SimCLR]. "Reconstructive / Auto-Encoding": an input $\hat x$ goes through a (large) encoder and a (small) decoder, and the output $x$ is the reconstruction target (reading $\hat x$ as the corrupted/masked image is an interpretation; the slide only shows the diagram) [He et al., CVPR 2022 = MAE] (p.6 diagram: $\hat x$ → encoder → decoder → $x$).
- **vs. previous / key difference**: Contrastive learning compares representations of two views (Siamese network: L03 p.8; L03–L05). MAE belongs to the reconstructive family: the target is the original image itself, not another view. Note the direction on p.6: the hat is on the **input** ($\hat x$) and the plain $x$ is the **output target**. (보충) The L02 inpainting pretext task (Context Encoders, L02 p.24–28) is an earlier member of the same family.
- **Keywords**: contrastive, Siamese, two views $x'$ / $x''$, reconstructive, auto-encoding, $\hat x$ (input) → $x$ (output target), SimCLR, MAE
- **Definition ↔ trap**: "MAE is a reconstructive (auto-encoding) method: from a masked input it reconstructs the original image." ↔ "MAE is a contrastive (Siamese) method: it compares two augmented views of the same image." (second trap on the p.6 diagram: "the input is $x$ and the output is $\hat x$" — direction reversed)
- 한 줄: SSL은 크게 두 갈래야. 두 view를 비교하는 contrastive/Siamese(SimCLR), 그리고 입력을 다시 만들어 내는 reconstructive/auto-encoding(MAE).

#### MAE: Masked Autoencoders — what is MAE? (He et al., CVPR 2022, p.7)
- **Problem**: BERT-style masked prediction worked very well in NLP (p.5), but vision did not have an equally simple and scalable recipe.
- **Core idea**: "Very simple method, but highly effective" / "BERT-like algorithm, but with crucial design changes for vision" / "Intriguing properties – better scalability and more from analysis" (p.7). Mask random image patches and reconstruct the missing pixels.
- **vs. previous / key difference**: Same masked-prediction idea as BERT, but with two vision-specific changes: a very high mask ratio (75%, p.23) and an asymmetric encoder-decoder where the encoder sees only visible patches (p.25). Unlike contrastive methods, it needs no second view and works with minimal augmentation (p.33–34).
- **Keywords**: Masked Autoencoders, simple but highly effective, BERT-like, crucial design changes for vision, scalability, scalable vision learners
- **Definition ↔ trap**: "MAE is a BERT-like algorithm, but with crucial design changes for vision." ↔ "MAE copies BERT's design exactly, including its encoder-only pre-training (mask tokens enter the encoder)."
- 한 줄: BERT처럼 "가리고 맞히기"를 이미지에 옮기되, vision에 맞게 설계를 바꾼 아주 단순한 방법이야.

#### How MAE works: random masking → encode visible patches → add mask tokens → reconstruct (p.9–12)
- **Problem**: We need a pretext task whose target comes from the image itself.
- **Core idea**: (1) "Random masking": split the image into patches and hide a random subset (p.9). (2) "Encode visible patches": only the visible patches go into the encoder (p.10). (3) "Add mask tokens": after the encoder, mask tokens are inserted at the positions of the missing patches (p.11). (4) "Reconstruct": the decoder takes all tokens and predicts the pixels of the image, compared with the original image as the target (p.12). (보충, 논문) The loss is MSE between the reconstructed and original pixels, computed only on the masked patches; the mask token is one shared, learned vector, and positional embeddings are added to all tokens in the decoder.
- **vs. previous / key difference**: The target is the original image (no label, no second view). Unlike BERT, the mask tokens are not given to the encoder; they enter only before the decoder.
- **Keywords**: random masking, patch, visible patches, encoder, mask tokens, decoder, reconstruct, target = original pixels, (보충) MSE on masked patches only
- **Definition ↔ trap**: "MAE encodes only the visible patches, then adds mask tokens and reconstructs the image with the decoder." ↔ "MAE replaces masked patches with mask tokens before the encoder, and the encoder processes all patches."
- 한 줄: patch를 무작위로 가리고 → 보이는 patch만 encoder에 넣고 → 그 뒤에 mask token을 끼워서 → decoder가 원래 이미지를 복원해.

#### Reconstruction examples and generalization (p.13–19)
- **Problem**: Does the model really "understand" the image, or does it only copy nearby pixels?
- **Core idea**: With 80% masked input, "MAE's guess" recovers the overall shape of the object compared with the "Ground truth" (p.13–15). Results are shown on "ImageNet val set (unseen)" and "COCO val set (unseen)" (p.16–17). "MAE Can Generalize": the slide shows reconstructions at 75%, 85% and 95% masking, and the outputs stay plausible (blurrier at 95%) (p.18–19). (보충, 논문) The model was trained with 75% masking, so 85% and 95% are higher than in training.
- **vs. previous / key difference**: The reconstructions are blurry in detail but semantically plausible, on images the model never saw in training. (보충) This suggests that the model learned object-level structure, not only local texture copying.
- **Keywords**: masked input 80%, MAE's guess, ground truth, unseen, ImageNet val, COCO val, generalize, 75% / 85% / 95% mask
- **Definition ↔ trap**: "MAE can give plausible reconstructions on unseen validation images, even at higher mask ratios (85%, 95%)." ↔ "MAE reconstructions are shown only on training images, because it cannot generalize to unseen images."
- 한 줄: 80%를 가려도 물체 모양을 그럴듯하게 복원하고, 학습 때 안 본 이미지나 더 높은 mask 비율(85%, 95%)에서도 통해.

#### BERT-like: Transformers — Vision Transformer (ViT) (Dosovitskiy et al., ICLR 2021, p.21–22)
- **Problem**: Masked auto-encoding needs a backbone that works on a set of tokens, so that some tokens can simply be removed or replaced.
- **Core idea**: Use ViT, the Transformer for images: "Less inductive bias" / "Non-overlapping tokenization" / "Easier for masked auto-encoding" / "Scalable — with larger models — on larger datasets" (p.21). Figure: the image is cut into patches, "Linear Projection of Flattened Patches" + "Patch + Position Embedding" → Transformer Encoder → MLP Head. p.22: ViT is behind BiT when pre-trained on ImageNet only, catches up on ImageNet-21k, and the largest model (ViT-H/14) goes above BiT on JFT-300M, so ViT benefits more from larger datasets. ((보충) BiT is a ResNet-based CNN.)
- **vs. previous / key difference**: This is the "BERT-like" part of MAE: like BERT, it uses a Transformer on tokens. (보충) A CNN slides overlapping filters over the image, so "removing" a patch is awkward; with non-overlapping patch tokens, a masked patch is just a token that is dropped.
- **Keywords**: Vision Transformer, ViT, Transformer encoder, patch, token, non-overlapping tokenization, less inductive bias, position embedding, scalable, larger models, larger datasets
- **Definition ↔ trap**: "Using a Transformer (ViT) is the BERT-like part of MAE; ViT has less inductive bias and non-overlapping tokenization, which makes masked auto-encoding easier." ↔ "Using ViT is one of the BERT-unlike design changes of MAE."
- 한 줄: 이미지를 겹치지 않는 patch token으로 자르는 ViT를 쓰니까, patch를 가리거나 빼기가 쉬워. 이건 BERT와 **같은**(BERT-like) 부분이야.

#### BERT-unlike: mask ratio (p.23)
- **Problem**: How much of the input should be masked so that the task is challenging?
- **Core idea**: "BERT: 15% is enough to create a challenging task" / "MAE: a high ratio of 75% - 80% is about optima" (p.23, ← 원문 'optima' 그대로, optimum의 뜻으로 보임).
- **vs. previous / key difference**: Much higher than BERT. (보충, 논문) Images are spatially redundant: a missing patch can often be filled in from its neighbors without understanding the object, so a low mask ratio makes the task too easy. A high ratio also means the encoder only processes about 25% of the patches (p.25, p.31).
- **Keywords**: mask ratio, 15% (BERT), 75%–80% (MAE), challenging task, about optima, (보충) redundancy
- **Definition ↔ trap**: "MAE uses a high mask ratio of about 75%, while BERT masks only 15%." ↔ "MAE uses a low mask ratio of about 15%, like BERT."
- 한 줄: BERT는 15%만 가려도 충분히 어렵지만, 이미지는 75–80%를 가려야 적당히 어려워져.

#### BERT-unlike: asymmetric encoder-decoder (p.24–25)
- **Problem**: BERT uses "encoder-only pre-training" (p.24): [MASK] tokens go into the same big encoder as the real tokens, and the encoder output itself predicts the missing words. With 75% masking, most of the big encoder's work would be spent on mask tokens.
- **Core idea**: "Large encoder on visible tokens" / "Small decoder on all tokens" / "Projection layer to connect the two" / "Very efficient when coupled with high mask ratio (75%)" (p.25).
- **vs. previous / key difference**: The two parts are asymmetric: the large encoder sees only the ~25% visible tokens, and the small decoder sees all tokens (visible + mask). (보충, 논문) Default decoder = 8 blocks, 512-dim, and it costs less than 10% of the encoder's computation per token. The decoder is used only during pre-training.
- **Keywords**: encoder-only (BERT), encoder-decoder (MAE), large encoder, visible tokens, small decoder, all tokens, projection layer, very efficient, high mask ratio, asymmetric
- **Definition ↔ trap**: "MAE uses a large encoder on visible tokens and a small decoder on all tokens, connected by a projection layer." ↔ "MAE uses a small encoder on all tokens and a large decoder on visible tokens."
- 한 줄: 큰 encoder는 보이는 25%만, 작은 decoder는 전부(보이는 것 + mask token)를 봐. 그래서 75% masking과 짝지으면 아주 효율적이야.

#### MAE for downstream tasks: encoder only (p.26)
- **Problem**: After pre-training, which part do we keep for the real task?
- **Core idea**: "After MAE pre-training, just throw away the decoder" / "Encoder is used for representations with full-sequence input" (p.26).
- **vs. previous / key difference**: The decoder exists only to make the pretext task possible. At downstream time there is no masking: the encoder gets all patches ("full-sequence input"). (보충) This is the same pattern as SimCLR throwing away the projection head g (L04) and L02's SSL paradigm: the pretext head is thrown away and the encoder is transferred (L02 p.16), then evaluated with a shallow/linear classifier on top (L02 p.18, 48).
- **Keywords**: throw away the decoder, encoder only, representations, full-sequence input, downstream
- **Definition ↔ trap**: "After MAE pre-training, the decoder is thrown away and the encoder is used with full-sequence input." ↔ "After MAE pre-training, the encoder is thrown away and the decoder is used to extract features."
- 한 줄: pre-training이 끝나면 decoder는 버리고, encoder에 가리지 않은 전체 patch를 넣어서 representation으로 써.

#### Experimental protocols: ft vs lin (p.28)
- **Problem**: How do we measure how good the pre-trained encoder is?
- **Core idea**: Pre-training dataset: ImageNet-1K. Architecture: "ViT-Large encoder, 512-dim decoder". Transfer task: ImageNet-1K classification. "ft": "end-to-end tuning with MAE as an initialization"; "lin": "linear probing, a single classifier on top of frozen encoder features" (p.28).
- **vs. previous / key difference**: ft updates the whole encoder; lin freezes the encoder and trains only one linear classifier, so lin checks the frozen features directly (same idea as L02 p.48 "linear classifiers on fixed features").
- **Keywords**: ImageNet-1K, ViT-Large, 512-dim decoder, fine-tuning (ft), end-to-end, initialization, linear probing (lin), frozen encoder features, single classifier
- **Definition ↔ trap**: "Linear probing trains a single classifier on top of frozen encoder features." ↔ "Linear probing fine-tunes the whole encoder end-to-end with MAE as an initialization."
- 한 줄: ft = MAE weight에서 시작해서 전부 다시 학습, lin = encoder는 얼리고 그 위 linear classifier 하나만 학습.

#### Analysis: decoder size (p.29)
- **Problem**: How big must the decoder be?
- **Core idea**: "Encoder has 24-blocks, 1024-dimensional" (p.29). Decoder depth: ft stays 84.4–84.9, but lin rises from 65.5 (1 block) to 73.5 (8 blocks). Decoder width: 512-dim gives the best (84.9 / 73.5); 768 and 1024 are not better. Default (gray) = 8 blocks, 512-dim.
- **vs. previous / key difference**: A decoder much smaller than the encoder (512 vs 1024 dim) is enough. Depth matters for linear probing, not much for fine-tuning. (보충, 논문 해석) With a deeper decoder, the last encoder layers do not have to specialize in pixel reconstruction, so the encoder features stay more abstract, which linear probing rewards.
- **Keywords**: decoder depth, decoder width, 8 blocks, 512-dim, lin sensitive, ft insensitive, encoder 24 blocks 1024-dim
- **Definition ↔ trap**: "Decoder depth matters much more for linear probing than for fine-tuning." ↔ "Decoder depth matters much more for fine-tuning than for linear probing."
- 한 줄: decoder는 encoder보다 훨씬 작아도 돼(512-dim). 깊이를 늘리면 lin이 크게 좋아지고 ft는 거의 그대로야.

#### Analysis: mask ratio (p.30)
- **Problem**: Which mask ratio is best, and is the answer the same for ft and lin?
- **Core idea**: Fine-tuning: 83.2 (10%) → peak 85.0 (60%), still 84.9 at 70–75%, drops to 84.5 (80%) and 83.0 (90%). Linear probing: 54.6 (10%) → rises steadily → peak 73.5 (75%), then 71.8 (80%) and 66.1 (90%) (p.30).
- **vs. previous / key difference**: A high ratio (around 75%) is good for both. Linear probing is much more sensitive to the ratio than fine-tuning (54.6 → 73.5 vs 83.2 → 85.0). Too high (90%) hurts both.
- **Keywords**: masking ratio curve, 75%, fine-tuning, linear probing, lin more sensitive, too high hurts
- **Definition ↔ trap**: "A high mask ratio around 75% works well for both fine-tuning and linear probing, and accuracy drops again at 90%." ↔ "Linear probing accuracy keeps increasing up to 90% masking, so the highest mask ratio is always best."
- 한 줄: 75% 근처가 ft·lin 모두 좋아. lin이 비율에 훨씬 민감하고, 90%까지 가면 둘 다 떨어져.

#### Analysis: mask token [M] in encoder (p.31)
- **Problem**: BERT puts [M] tokens into the encoder ("Encoder w/[M] is default in BERT"). Should MAE do the same?
- **Core idea**: "Big domain gap for linear probing" / "Pre-train sees 25% of the images only, while evaluation sees 100%" (p.31). Table: encoder w/ [M] = 84.2 ft / 59.6 lin / 3.3× FLOPs; encoder w/o [M] = 84.9 / 73.5 / 1× (default).
- **vs. previous / key difference**: Skipping [M] in the encoder is both better (lin +13.9) and cheaper (3.3× fewer FLOPs). (보충, 해석) With [M], 75% of the encoder's input during pre-training is mask tokens that never appear in real images at evaluation, so the frozen features used by linear probing do not match well.
- **Keywords**: mask token [M], encoder w/ [M] (BERT default), encoder w/o [M] (MAE), domain gap, linear probing, 25% vs 100%, FLOPs 3.3×
- **Definition ↔ trap**: "MAE's encoder does not take mask tokens; using [M] in the encoder, as in BERT, gives a big domain gap for linear probing and costs 3.3× FLOPs." ↔ "MAE's encoder takes mask tokens as in BERT, because this improves linear probing."
- 한 줄: [M]을 encoder에 넣으면(BERT식) lin이 크게 떨어지고 계산은 3.3배야. 그래서 [M]은 decoder에만 넣어.

#### Analysis: reconstruction target (p.32)
- **Problem**: What exactly should the decoder predict?
- **Core idea**: "Pixels with normalization: per-patch -- minus mean, divide by std" / "PCA: only low-frequency component is retained" / "dVAE token: from DALLE, expensive to compute" [Ramesh ICML 2021, Bao ICLR 2022] (p.32). Table: pixel (w/o norm) 84.9 / 73.5 (default), pixel (w/ norm) 85.4 / 73.9 (best), PCA 84.6 / 72.3, dVAE token 85.3 / 71.6.
- **vs. previous / key difference**: Simple normalized pixels are best on both ft and lin. The dVAE token target (BEiT style, needs DALL-E's tokenizer) is not better on lin and is expensive. PCA throws away high-frequency detail and is worse.
- **Keywords**: reconstruction target, pixels, per-patch normalization, mean, std, PCA, low-frequency, dVAE token, DALL-E, BEiT, expensive
- **Definition ↔ trap**: "Per-patch normalized pixels (minus mean, divide by std) work best as the target, and dVAE tokens are expensive to compute." ↔ "dVAE tokens from DALL-E work best as the target."
- 한 줄: target은 patch마다 평균 빼고 std로 나눈 pixel이 제일 좋아. dVAE token은 비싸고 더 낫지도 않아.

#### Analysis: augmentations (p.33–34)
- **Problem**: Does MAE need strong data augmentation like contrastive methods do?
- **Core idea**: "MAE can work with minimal data augmentation" (p.33). Table: none 84.0 / 65.7, crop fixed size 84.7 / 73.1, crop rand size 84.9 / 73.5 (default, best), crop + color jit 84.3 / 71.9. "For Siamese learning, augmentation is crucial" (p.34: two views $x_1$, $x_2$ → weight-sharing encoders → $p_1$, $p_2$ similarity).
- **vs. previous / key difference**: Contrastive/Siamese methods define the positive pair through augmentation, so the views must differ (L04). MAE's task comes from random masking, so only cropping is used, and adding color jitter even hurts. (보충, 논문) Random masking makes a new task every iteration, so it acts like augmentation itself.
- **Keywords**: minimal data augmentation, crop (rand size), color jitter hurts, none still works, Siamese, augmentation is crucial
- **Definition ↔ trap**: "MAE can work with minimal data augmentation, while for Siamese learning augmentation is crucial." ↔ "MAE needs strong augmentation such as color jittering, just like Siamese learning."
- 한 줄: MAE는 random crop 정도면 충분하고 color jitter는 오히려 손해야. 두 view가 필요한 Siamese 학습은 augmentation이 핵심이야.

#### Scalability: longer training, larger models, transfer (p.36–40)
- **Problem**: "Scalable vision learner" means: does it keep improving with more training and bigger models?
- **Core idea**: Longer training: ft 82.3 → 85.1 and lin 57.3 → 75.1 from 100 to 1600 epochs, still improving; "Wall-clock speed still efficient thanks to MAE design" (p.36). Larger models: ViT-B/16 → ViT-L/16 → ViT-H/14 keep improving, while supervised IN1K training does not scale the same way; "+4%" (p.38 arrow: MAE ViT-H/14 vs supervised IN1K trained by the authors, "our impl."). Separately, the p.38 box says "new SOTA on ImageNet-1K (no extra data): 87.8%" ← the graph's ViT-H/14 point is about 86.9, so 87.8% is not that point; the slide does not name the model ((보충, 논문) it is ViT-H at 448 resolution, the "ViT-H448" column on p.39). "new SOTA on 5 large-scale classification datasets" and "on 4 ImageNet robust evaluations" (p.39). "COCO detection: +4.0%", "ADE20K segmentation: +3.7%" (p.40).
- **vs. previous / key difference**: Accuracy grows with model size using only ImageNet-1K. In transfer, the circled gains are MAE vs supervised IN1K pre-training with ViT-L (COCO 53.3 vs 49.3, ADE20K 53.6 vs 49.9). MAE is also the best or tied best against MoCo v3 and BEiT in the p.40 tables (COCO ViT-L ties BEiT at 53.3), and BEiT needs extra DALL-E data ("IN1K+DALLE").
- **Keywords**: longer training, 1600 epochs, wall-clock efficient, larger models, ViT-B/L/H, new SOTA 87.8% (p.38 box), no extra data, transfer, COCO detection, ADE20K segmentation
- **Definition ↔ trap**: "MAE keeps improving with longer training and larger models, and its wall-clock speed is still efficient thanks to its design." ↔ "MAE stops improving after 100 epochs, so it does not scale to longer training."
- 한 줄: 오래 학습할수록, model이 클수록 계속 좋아지고, 그래도 학습 시간은 효율적이야. detection·segmentation으로 옮겨도 잘 돼.

#### Scalability: sequence length (Hu et al., p.41)
- **Problem**: Besides model size and training length, can the input sequence length be scaled?
- **Core idea**: "Longer sequence length during pre-training, but fixed length during downstream transfers" (p.41). Plots: COCO detection box AP vs pre-training sequence length $L$ (200–1000) for ViT-L and ViT-B, with COCO pre-training and ImageNet-1K pre-training.
- **vs. previous / key difference**: ViT-L's AP rises with $L$ (and flattens around 800–1000 with ImageNet-1K pre-training); ViT-B's curve rises then dips at the longest lengths. The downstream cost does not grow, because the transfer length is fixed. (← slide cite "arXiv 2202.04639"; 내용과 맞는 논문은 arXiv 2210.07224)
- **Keywords**: sequence length, longer during pre-training, fixed during downstream transfer, COCO box AP, ViT-L, ViT-B
- **Definition ↔ trap**: "A longer sequence length is used during pre-training, but the length is fixed during downstream transfers." ↔ "A longer sequence length is used in both pre-training and downstream transfer."
- 한 줄: pre-training 때만 token 수(sequence length)를 늘리고 downstream에선 길이를 고정해. 그래도 detection이 좋아져.

#### Take-aways (p.42)
- **Problem**: What is the lesson of the lecture?
- **Core idea**: "Self-supervised learning aims at scalable representation learning" / "Masked auto-encoders can serve as scalable vision learners" / "Exciting years ahead in this direction!" (p.42). p.43 "Next Week.. Self-supervised learning from masked video and audio.." is after the final exam (시험 범위 아님).
- **vs. previous / key difference**: The goal of SSL is not only "no labels" but "scalable": more data and bigger models should keep helping.
- **Keywords**: scalable representation learning, scalable vision learners
- **Definition ↔ trap**: "Masked auto-encoders can serve as scalable vision learners." ↔ "Masked auto-encoders work only for small models and small datasets."
- 한 줄: SSL의 목표는 scalable representation learning이고, MAE는 그걸 vision에서 해내는 단순한 방법이야.

### Must-know definitions & distinctions
- **Self-supervised learning**: "Pre-train representations without labels for downstream tasks" (p.4); "Scalable: use unlimited data to train unlimited-sized models" (p.5).
- **Contrastive / Siamese vs Reconstructive / Auto-Encoding**: two views $x'$, $x''$ compared (SimCLR; Siamese network L03 p.8) ↔ input $\hat x$ → encoder → decoder → output $x$ as the reconstruction target (MAE) (p.6).
- **MAE**: "Very simple method, but highly effective"; "BERT-like algorithm, but with crucial design changes for vision" (p.7).
- **MAE pipeline**: Random masking → Encode visible patches → Add mask tokens → Reconstruct (p.9–12). (보충) MSE loss on masked patches only.
- **Mask token [M]**: marks a missing patch; in MAE it is added **after** the encoder, before the decoder (p.11, 31). (보충) one shared, learned vector + positional embedding.
- **BERT-like**: Transformers / ViT — "Less inductive bias", "Non-overlapping tokenization", "Easier for masked auto-encoding", "Scalable" (p.21).
- **BERT-unlike 1, mask ratio**: BERT 15% vs MAE "75% - 80% is about optima" (p.23).
- **BERT-unlike 2, encoder-decoder**: BERT "encoder-only pre-training" (p.24) vs MAE "Large encoder on visible tokens", "Small decoder on all tokens", "Projection layer to connect the two" (p.25).
- **Efficiency**: "Very efficient when coupled with high mask ratio (75%)" (p.25); "Wall-clock speed still efficient thanks to MAE design" (p.36).
- **Downstream**: "just throw away the decoder"; "Encoder is used for representations with full-sequence input" (p.26).
- **ft vs lin**: "end-to-end tuning with MAE as an initialization" vs "linear probing, a single classifier on top of frozen encoder features" (p.28).
- **Decoder size**: 512-dim, 8 blocks is the default; depth helps lin a lot, ft barely (p.29).
- **Mask ratio curve**: ~75% best for lin (73.5), ft flat around 60–75%; 90% hurts both (p.30).
- **[M] in encoder**: "Encoder w/[M] is default in BERT"; "Big domain gap for linear probing"; w/o [M] better and 3.3× cheaper (p.31).
- **Reconstruction target**: per-patch normalized pixels best; PCA keeps only low frequencies; dVAE token "from DALLE, expensive to compute" (p.32).
- **Augmentation**: "MAE can work with minimal data augmentation" ↔ "For Siamese learning, augmentation is crucial" (p.33–34).
- **Scalability**: longer training, larger models (ViT-B → L → H keep improving; the p.38 box reports a new SOTA of 87.8% on IN-1K without extra data, model not named on the slide), transfer gains (COCO +4.0%, ADE20K +3.7%) (p.36–40); sequence length longer only in pre-training (p.41).
- **Take-away**: "Masked auto-encoders can serve as scalable vision learners" (p.42).
