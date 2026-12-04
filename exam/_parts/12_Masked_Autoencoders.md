# 12. Masked Autoencoders (MAE) — Core Ideas & Question Pool

> 기말 형식 기준이야 (`exam/PLAYBOOK.md` 7장, 형식은 공지 전까지 중간과 같다고 가정).
> T/F엔 전부 `Why (EN)`을 붙였고, False엔 `Corrected (EN)`도 붙였어. T/F 14개 중 True가 7개야.
> 코드 빈칸은 D의 F7–F10(짧은 조각 + 과정 설명)과 `exam/pseudocode_final.md`의 L12 카드(MAE-1–)에 있어. D의 조각 네 개는 torch dummy tensor로 돌려서 확인했어 (unshuffle 후 위치가 원래 patch와 맞나, visible 자리 예측엔 gradient가 0인가, linear probing에서 encoder에 grad가 안 생기나).
> 슬라이드 cite (웹 확인):
> - MAE = He, Chen, Xie, Li, Dollár & Girshick, "Masked Autoencoders Are Scalable Vision Learners", CVPR 2022 (p.6–7, 일치)
> - ViT = Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", ICLR 2021 (p.21–22, 일치)
> - BERT = Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", NAACL 2019 (p.5, 7, 23–26, 일치. p.25–26의 cite도 BERT로 붙어 있어 ← MAE 그림인데 BERT cite가 복사된 것으로 보임)
> - GPT-3 = Brown et al., "Language Models are Few-Shot Learners", NeurIPS 2020 (p.5, 일치)
> - SimCLR = Chen et al., "A Simple Framework for Contrastive Learning of Visual Representations", ICML 2020 (p.6, 일치)
> - DALL-E = Ramesh et al., "Zero-Shot Text-to-Image Generation", ICML 2021 (p.32, 일치) · BEiT = Bao et al., "BEiT: BERT Pre-Training of Image Transformers", ICLR 2022 (p.32, 일치)
> - Sequence length = Hu, Debnath, Xie & Chen, "Exploring Long-Sequence Masked Autoencoders" (2022). 내용이 p.41과 맞는 논문은 이거고 arXiv 번호는 **2210.07224**야 (검색 기준) ← slide엔 "arXiv 2202.04639" (다른 논문(Point-Level Region Contrast)의 번호라고 검수자가 확인).
> "(보충)" 표시는 슬라이드에 없는 해석·논문 디테일이야. 슬라이드 문장으로 답해야 하는 시험에선 비중을 낮게 둬.
> 표 숫자는 시험 비중이 낮아서 C에 2문제(Q9, Q14)만 넣었어. 둘 다 "어느 쪽으로 움직였나"를 묻는 문제야.

## A. Core ideas (one block per method/paper/concept, in lecture order)

### Self-supervised learning: pre-train without labels, scalable (p.4–5)
- **Problem**: Labels are expensive, so a model trained only on labeled data cannot use the huge amount of unlabeled data. In vision, it was not yet clear which self-supervised method scales like BERT and GPT-3 did in language (p.5: "Language" box with BERT and GPT-3 ↔ "Vision" box with a question mark).
- **Core idea**: "Pre-train representations without labels for downstream tasks" (p.4: unsupervised pre-training → image classification, object detection and segmentation, human understanding). "Scalable: use unlimited data to train unlimited-sized models" / "Tremendously successful in NLP" (p.5).
- **vs. previous / key difference**: (L08–L11 이어서) Weakly-supervised learning uses cheaper labels and active learning picks which samples to label, but both still need human labels. Here the target comes from the data itself, so no label is needed in pre-training at all.
- **Keywords**: pre-train, without labels, downstream tasks, scalable, unlimited data, unlimited-sized models, NLP (BERT, GPT-3)
- **Definition ↔ trap**: "Self-supervised learning pre-trains representations without labels for downstream tasks, and it is scalable because it can use unlimited data." ↔ "Self-supervised learning needs a small labeled set during pre-training, so its scalability is limited by the labeling budget."
- 한 줄: label 없이 data만으로 미리 학습(pre-train)해 두고 downstream task에 가져다 써. label이 필요 없으니 data와 model을 계속 키울 수 있어(scalable).

### Two families of SSL: Contrastive / Siamese vs Reconstructive / Auto-Encoding (p.6)
- **Problem**: There are two main ways to make a training signal from unlabeled images.
- **Core idea**: "Contrastive / Siamese": make two views $x'$, $x''$ of the same image $x$ and pass them through two encoders (p.34 labels them "weight sharing"), then compare the outputs [Chen et al., ICML 2020 = SimCLR]. "Reconstructive / Auto-Encoding": an input $\hat x$ goes through a (large) encoder and a (small) decoder, and the output $x$ is the reconstruction target (reading $\hat x$ as the corrupted/masked image is an interpretation; the slide only shows the diagram) [He et al., CVPR 2022 = MAE] (p.6 diagram: $\hat x$ → encoder → decoder → $x$).
- **vs. previous / key difference**: Contrastive learning compares representations of two views (Siamese network: L03 p.8; L03–L05). MAE belongs to the reconstructive family: the target is the original image itself, not another view. Note the direction on p.6: the hat is on the **input** ($\hat x$) and the plain $x$ is the **output target**. (보충) The L02 inpainting pretext task (Context Encoders, L02 p.24–28) is an earlier member of the same family.
- **Keywords**: contrastive, Siamese, two views $x'$ / $x''$, reconstructive, auto-encoding, $\hat x$ (input) → $x$ (output target), SimCLR, MAE
- **Definition ↔ trap**: "MAE is a reconstructive (auto-encoding) method: from a masked input it reconstructs the original image." ↔ "MAE is a contrastive (Siamese) method: it compares two augmented views of the same image." (second trap on the p.6 diagram: "the input is $x$ and the output is $\hat x$" — direction reversed)
- 한 줄: SSL은 크게 두 갈래야. 두 view를 비교하는 contrastive/Siamese(SimCLR), 그리고 입력을 다시 만들어 내는 reconstructive/auto-encoding(MAE).

### MAE: Masked Autoencoders — what is MAE? (He et al., CVPR 2022, p.7)
- **Problem**: BERT-style masked prediction worked very well in NLP (p.5), but vision did not have an equally simple and scalable recipe.
- **Core idea**: "Very simple method, but highly effective" / "BERT-like algorithm, but with crucial design changes for vision" / "Intriguing properties – better scalability and more from analysis" (p.7). Mask random image patches and reconstruct the missing pixels.
- **vs. previous / key difference**: Same masked-prediction idea as BERT, but with two vision-specific changes: a very high mask ratio (75%, p.23) and an asymmetric encoder-decoder where the encoder sees only visible patches (p.25). Unlike contrastive methods, it needs no second view and works with minimal augmentation (p.33–34).
- **Keywords**: Masked Autoencoders, simple but highly effective, BERT-like, crucial design changes for vision, scalability, scalable vision learners
- **Definition ↔ trap**: "MAE is a BERT-like algorithm, but with crucial design changes for vision." ↔ "MAE copies BERT's design exactly, including its encoder-only pre-training (mask tokens enter the encoder)."
- 한 줄: BERT처럼 "가리고 맞히기"를 이미지에 옮기되, vision에 맞게 설계를 바꾼 아주 단순한 방법이야.

### How MAE works: random masking → encode visible patches → add mask tokens → reconstruct (p.9–12)
- **Problem**: We need a pretext task whose target comes from the image itself.
- **Core idea**: (1) "Random masking": split the image into patches and hide a random subset (p.9). (2) "Encode visible patches": only the visible patches go into the encoder (p.10). (3) "Add mask tokens": after the encoder, mask tokens are inserted at the positions of the missing patches (p.11). (4) "Reconstruct": the decoder takes all tokens and predicts the pixels of the image, compared with the original image as the target (p.12). (보충, 논문) The loss is MSE between the reconstructed and original pixels, computed only on the masked patches; the mask token is one shared, learned vector, and positional embeddings are added to all tokens in the decoder.
- **vs. previous / key difference**: The target is the original image (no label, no second view). Unlike BERT, the mask tokens are not given to the encoder; they enter only before the decoder.
- **Keywords**: random masking, patch, visible patches, encoder, mask tokens, decoder, reconstruct, target = original pixels, (보충) MSE on masked patches only
- **Definition ↔ trap**: "MAE encodes only the visible patches, then adds mask tokens and reconstructs the image with the decoder." ↔ "MAE replaces masked patches with mask tokens before the encoder, and the encoder processes all patches."
- 한 줄: patch를 무작위로 가리고 → 보이는 patch만 encoder에 넣고 → 그 뒤에 mask token을 끼워서 → decoder가 원래 이미지를 복원해.

### Reconstruction examples and generalization (p.13–19)
- **Problem**: Does the model really "understand" the image, or does it only copy nearby pixels?
- **Core idea**: With 80% masked input, "MAE's guess" recovers the overall shape of the object compared with the "Ground truth" (p.13–15). Results are shown on "ImageNet val set (unseen)" and "COCO val set (unseen)" (p.16–17). "MAE Can Generalize": the slide shows reconstructions at 75%, 85% and 95% masking, and the outputs stay plausible (blurrier at 95%) (p.18–19). (보충, 논문) The model was trained with 75% masking, so 85% and 95% are higher than in training.
- **vs. previous / key difference**: The reconstructions are blurry in detail but semantically plausible, on images the model never saw in training. (보충) This suggests that the model learned object-level structure, not only local texture copying.
- **Keywords**: masked input 80%, MAE's guess, ground truth, unseen, ImageNet val, COCO val, generalize, 75% / 85% / 95% mask
- **Definition ↔ trap**: "MAE can give plausible reconstructions on unseen validation images, even at higher mask ratios (85%, 95%)." ↔ "MAE reconstructions are shown only on training images, because it cannot generalize to unseen images."
- 한 줄: 80%를 가려도 물체 모양을 그럴듯하게 복원하고, 학습 때 안 본 이미지나 더 높은 mask 비율(85%, 95%)에서도 통해.

### BERT-like: Transformers — Vision Transformer (ViT) (Dosovitskiy et al., ICLR 2021, p.21–22)
- **Problem**: Masked auto-encoding needs a backbone that works on a set of tokens, so that some tokens can simply be removed or replaced.
- **Core idea**: Use ViT, the Transformer for images: "Less inductive bias" / "Non-overlapping tokenization" / "Easier for masked auto-encoding" / "Scalable — with larger models — on larger datasets" (p.21). Figure: the image is cut into patches, "Linear Projection of Flattened Patches" + "Patch + Position Embedding" → Transformer Encoder → MLP Head. p.22: ViT is behind BiT when pre-trained on ImageNet only, catches up on ImageNet-21k, and the largest model (ViT-H/14) goes above BiT on JFT-300M, so ViT benefits more from larger datasets. ((보충) BiT is a ResNet-based CNN.)
- **vs. previous / key difference**: This is the "BERT-like" part of MAE: like BERT, it uses a Transformer on tokens. (보충) A CNN slides overlapping filters over the image, so "removing" a patch is awkward; with non-overlapping patch tokens, a masked patch is just a token that is dropped.
- **Keywords**: Vision Transformer, ViT, Transformer encoder, patch, token, non-overlapping tokenization, less inductive bias, position embedding, scalable, larger models, larger datasets
- **Definition ↔ trap**: "Using a Transformer (ViT) is the BERT-like part of MAE; ViT has less inductive bias and non-overlapping tokenization, which makes masked auto-encoding easier." ↔ "Using ViT is one of the BERT-unlike design changes of MAE."
- 한 줄: 이미지를 겹치지 않는 patch token으로 자르는 ViT를 쓰니까, patch를 가리거나 빼기가 쉬워. 이건 BERT와 **같은**(BERT-like) 부분이야.

### BERT-unlike: mask ratio (p.23)
- **Problem**: How much of the input should be masked so that the task is challenging?
- **Core idea**: "BERT: 15% is enough to create a challenging task" / "MAE: a high ratio of 75% - 80% is about optima" (p.23, ← 원문 'optima' 그대로, optimum의 뜻으로 보임).
- **vs. previous / key difference**: Much higher than BERT. (보충, 논문) Images are spatially redundant: a missing patch can often be filled in from its neighbors without understanding the object, so a low mask ratio makes the task too easy. A high ratio also means the encoder only processes about 25% of the patches (p.25, p.31).
- **Keywords**: mask ratio, 15% (BERT), 75%–80% (MAE), challenging task, about optima, (보충) redundancy
- **Definition ↔ trap**: "MAE uses a high mask ratio of about 75%, while BERT masks only 15%." ↔ "MAE uses a low mask ratio of about 15%, like BERT."
- 한 줄: BERT는 15%만 가려도 충분히 어렵지만, 이미지는 75–80%를 가려야 적당히 어려워져.

### BERT-unlike: asymmetric encoder-decoder (p.24–25)
- **Problem**: BERT uses "encoder-only pre-training" (p.24): [MASK] tokens go into the same big encoder as the real tokens, and the encoder output itself predicts the missing words. With 75% masking, most of the big encoder's work would be spent on mask tokens.
- **Core idea**: "Large encoder on visible tokens" / "Small decoder on all tokens" / "Projection layer to connect the two" / "Very efficient when coupled with high mask ratio (75%)" (p.25).
- **vs. previous / key difference**: The two parts are asymmetric: the large encoder sees only the ~25% visible tokens, and the small decoder sees all tokens (visible + mask). (보충, 논문) Default decoder = 8 blocks, 512-dim, and it costs less than 10% of the encoder's computation per token. The decoder is used only during pre-training.
- **Keywords**: encoder-only (BERT), encoder-decoder (MAE), large encoder, visible tokens, small decoder, all tokens, projection layer, very efficient, high mask ratio, asymmetric
- **Definition ↔ trap**: "MAE uses a large encoder on visible tokens and a small decoder on all tokens, connected by a projection layer." ↔ "MAE uses a small encoder on all tokens and a large decoder on visible tokens."
- 한 줄: 큰 encoder는 보이는 25%만, 작은 decoder는 전부(보이는 것 + mask token)를 봐. 그래서 75% masking과 짝지으면 아주 효율적이야.

### MAE for downstream tasks: encoder only (p.26)
- **Problem**: After pre-training, which part do we keep for the real task?
- **Core idea**: "After MAE pre-training, just throw away the decoder" / "Encoder is used for representations with full-sequence input" (p.26).
- **vs. previous / key difference**: The decoder exists only to make the pretext task possible. At downstream time there is no masking: the encoder gets all patches ("full-sequence input"). (보충) This is the same pattern as SimCLR throwing away the projection head g (L04) and L02's SSL paradigm: the pretext head is thrown away and the encoder is transferred (L02 p.16), then evaluated with a shallow/linear classifier on top (L02 p.18, 48).
- **Keywords**: throw away the decoder, encoder only, representations, full-sequence input, downstream
- **Definition ↔ trap**: "After MAE pre-training, the decoder is thrown away and the encoder is used with full-sequence input." ↔ "After MAE pre-training, the encoder is thrown away and the decoder is used to extract features."
- 한 줄: pre-training이 끝나면 decoder는 버리고, encoder에 가리지 않은 전체 patch를 넣어서 representation으로 써.

### Experimental protocols: ft vs lin (p.28)
- **Problem**: How do we measure how good the pre-trained encoder is?
- **Core idea**: Pre-training dataset: ImageNet-1K. Architecture: "ViT-Large encoder, 512-dim decoder". Transfer task: ImageNet-1K classification. "ft": "end-to-end tuning with MAE as an initialization"; "lin": "linear probing, a single classifier on top of frozen encoder features" (p.28).
- **vs. previous / key difference**: ft updates the whole encoder; lin freezes the encoder and trains only one linear classifier, so lin checks the frozen features directly (same idea as L02 p.48 "linear classifiers on fixed features").
- **Keywords**: ImageNet-1K, ViT-Large, 512-dim decoder, fine-tuning (ft), end-to-end, initialization, linear probing (lin), frozen encoder features, single classifier
- **Definition ↔ trap**: "Linear probing trains a single classifier on top of frozen encoder features." ↔ "Linear probing fine-tunes the whole encoder end-to-end with MAE as an initialization."
- 한 줄: ft = MAE weight에서 시작해서 전부 다시 학습, lin = encoder는 얼리고 그 위 linear classifier 하나만 학습.

### Analysis: decoder size (p.29)
- **Problem**: How big must the decoder be?
- **Core idea**: "Encoder has 24-blocks, 1024-dimensional" (p.29). Decoder depth: ft stays 84.4–84.9, but lin rises from 65.5 (1 block) to 73.5 (8 blocks). Decoder width: 512-dim gives the best (84.9 / 73.5); 768 and 1024 are not better. Default (gray) = 8 blocks, 512-dim.
- **vs. previous / key difference**: A decoder much smaller than the encoder (512 vs 1024 dim) is enough. Depth matters for linear probing, not much for fine-tuning. (보충, 논문 해석) With a deeper decoder, the last encoder layers do not have to specialize in pixel reconstruction, so the encoder features stay more abstract, which linear probing rewards.
- **Keywords**: decoder depth, decoder width, 8 blocks, 512-dim, lin sensitive, ft insensitive, encoder 24 blocks 1024-dim
- **Definition ↔ trap**: "Decoder depth matters much more for linear probing than for fine-tuning." ↔ "Decoder depth matters much more for fine-tuning than for linear probing."
- 한 줄: decoder는 encoder보다 훨씬 작아도 돼(512-dim). 깊이를 늘리면 lin이 크게 좋아지고 ft는 거의 그대로야.

### Analysis: mask ratio (p.30)
- **Problem**: Which mask ratio is best, and is the answer the same for ft and lin?
- **Core idea**: Fine-tuning: 83.2 (10%) → peak 85.0 (60%), still 84.9 at 70–75%, drops to 84.5 (80%) and 83.0 (90%). Linear probing: 54.6 (10%) → rises steadily → peak 73.5 (75%), then 71.8 (80%) and 66.1 (90%) (p.30).
- **vs. previous / key difference**: A high ratio (around 75%) is good for both. Linear probing is much more sensitive to the ratio than fine-tuning (54.6 → 73.5 vs 83.2 → 85.0). Too high (90%) hurts both.
- **Keywords**: masking ratio curve, 75%, fine-tuning, linear probing, lin more sensitive, too high hurts
- **Definition ↔ trap**: "A high mask ratio around 75% works well for both fine-tuning and linear probing, and accuracy drops again at 90%." ↔ "Linear probing accuracy keeps increasing up to 90% masking, so the highest mask ratio is always best."
- 한 줄: 75% 근처가 ft·lin 모두 좋아. lin이 비율에 훨씬 민감하고, 90%까지 가면 둘 다 떨어져.

### Analysis: mask token [M] in encoder (p.31)
- **Problem**: BERT puts [M] tokens into the encoder ("Encoder w/[M] is default in BERT"). Should MAE do the same?
- **Core idea**: "Big domain gap for linear probing" / "Pre-train sees 25% of the images only, while evaluation sees 100%" (p.31). Table: encoder w/ [M] = 84.2 ft / 59.6 lin / 3.3× FLOPs; encoder w/o [M] = 84.9 / 73.5 / 1× (default).
- **vs. previous / key difference**: Skipping [M] in the encoder is both better (lin +13.9) and cheaper (3.3× fewer FLOPs). (보충, 해석) With [M], 75% of the encoder's input during pre-training is mask tokens that never appear in real images at evaluation, so the frozen features used by linear probing do not match well.
- **Keywords**: mask token [M], encoder w/ [M] (BERT default), encoder w/o [M] (MAE), domain gap, linear probing, 25% vs 100%, FLOPs 3.3×
- **Definition ↔ trap**: "MAE's encoder does not take mask tokens; using [M] in the encoder, as in BERT, gives a big domain gap for linear probing and costs 3.3× FLOPs." ↔ "MAE's encoder takes mask tokens as in BERT, because this improves linear probing."
- 한 줄: [M]을 encoder에 넣으면(BERT식) lin이 크게 떨어지고 계산은 3.3배야. 그래서 [M]은 decoder에만 넣어.

### Analysis: reconstruction target (p.32)
- **Problem**: What exactly should the decoder predict?
- **Core idea**: "Pixels with normalization: per-patch -- minus mean, divide by std" / "PCA: only low-frequency component is retained" / "dVAE token: from DALLE, expensive to compute" [Ramesh ICML 2021, Bao ICLR 2022] (p.32). Table: pixel (w/o norm) 84.9 / 73.5 (default), pixel (w/ norm) 85.4 / 73.9 (best), PCA 84.6 / 72.3, dVAE token 85.3 / 71.6.
- **vs. previous / key difference**: Simple normalized pixels are best on both ft and lin. The dVAE token target (BEiT style, needs DALL-E's tokenizer) is not better on lin and is expensive. PCA throws away high-frequency detail and is worse.
- **Keywords**: reconstruction target, pixels, per-patch normalization, mean, std, PCA, low-frequency, dVAE token, DALL-E, BEiT, expensive
- **Definition ↔ trap**: "Per-patch normalized pixels (minus mean, divide by std) work best as the target, and dVAE tokens are expensive to compute." ↔ "dVAE tokens from DALL-E work best as the target."
- 한 줄: target은 patch마다 평균 빼고 std로 나눈 pixel이 제일 좋아. dVAE token은 비싸고 더 낫지도 않아.

### Analysis: augmentations (p.33–34)
- **Problem**: Does MAE need strong data augmentation like contrastive methods do?
- **Core idea**: "MAE can work with minimal data augmentation" (p.33). Table: none 84.0 / 65.7, crop fixed size 84.7 / 73.1, crop rand size 84.9 / 73.5 (default, best), crop + color jit 84.3 / 71.9. "For Siamese learning, augmentation is crucial" (p.34: two views $x_1$, $x_2$ → weight-sharing encoders → $p_1$, $p_2$ similarity).
- **vs. previous / key difference**: Contrastive/Siamese methods define the positive pair through augmentation, so the views must differ (L04). MAE's task comes from random masking, so only cropping is used, and adding color jitter even hurts. (보충, 논문) Random masking makes a new task every iteration, so it acts like augmentation itself.
- **Keywords**: minimal data augmentation, crop (rand size), color jitter hurts, none still works, Siamese, augmentation is crucial
- **Definition ↔ trap**: "MAE can work with minimal data augmentation, while for Siamese learning augmentation is crucial." ↔ "MAE needs strong augmentation such as color jittering, just like Siamese learning."
- 한 줄: MAE는 random crop 정도면 충분하고 color jitter는 오히려 손해야. 두 view가 필요한 Siamese 학습은 augmentation이 핵심이야.

### Scalability: longer training, larger models, transfer (p.36–40)
- **Problem**: "Scalable vision learner" means: does it keep improving with more training and bigger models?
- **Core idea**: Longer training: ft 82.3 → 85.1 and lin 57.3 → 75.1 from 100 to 1600 epochs, still improving; "Wall-clock speed still efficient thanks to MAE design" (p.36). Larger models: ViT-B/16 → ViT-L/16 → ViT-H/14 keep improving, while supervised IN1K training does not scale the same way; "+4%" (p.38 arrow: MAE ViT-H/14 vs supervised IN1K trained by the authors, "our impl."). Separately, the p.38 box says "new SOTA on ImageNet-1K (no extra data): 87.8%" ← the graph's ViT-H/14 point is about 86.9, so 87.8% is not that point; the slide does not name the model ((보충, 논문) it is ViT-H at 448 resolution, the "ViT-H448" column on p.39). "new SOTA on 5 large-scale classification datasets" and "on 4 ImageNet robust evaluations" (p.39). "COCO detection: +4.0%", "ADE20K segmentation: +3.7%" (p.40).
- **vs. previous / key difference**: Accuracy grows with model size using only ImageNet-1K. In transfer, the circled gains are MAE vs supervised IN1K pre-training with ViT-L (COCO 53.3 vs 49.3, ADE20K 53.6 vs 49.9). MAE is also the best or tied best against MoCo v3 and BEiT in the p.40 tables (COCO ViT-L ties BEiT at 53.3), and BEiT needs extra DALL-E data ("IN1K+DALLE").
- **Keywords**: longer training, 1600 epochs, wall-clock efficient, larger models, ViT-B/L/H, new SOTA 87.8% (p.38 box), no extra data, transfer, COCO detection, ADE20K segmentation
- **Definition ↔ trap**: "MAE keeps improving with longer training and larger models, and its wall-clock speed is still efficient thanks to its design." ↔ "MAE stops improving after 100 epochs, so it does not scale to longer training."
- 한 줄: 오래 학습할수록, model이 클수록 계속 좋아지고, 그래도 학습 시간은 효율적이야. detection·segmentation으로 옮겨도 잘 돼.

### Scalability: sequence length (Hu et al., p.41)
- **Problem**: Besides model size and training length, can the input sequence length be scaled?
- **Core idea**: "Longer sequence length during pre-training, but fixed length during downstream transfers" (p.41). Plots: COCO detection box AP vs pre-training sequence length $L$ (200–1000) for ViT-L and ViT-B, with COCO pre-training and ImageNet-1K pre-training.
- **vs. previous / key difference**: ViT-L's AP rises with $L$ (and flattens around 800–1000 with ImageNet-1K pre-training); ViT-B's curve rises then dips at the longest lengths. The downstream cost does not grow, because the transfer length is fixed. (← slide cite "arXiv 2202.04639"; 내용과 맞는 논문은 arXiv 2210.07224)
- **Keywords**: sequence length, longer during pre-training, fixed during downstream transfer, COCO box AP, ViT-L, ViT-B
- **Definition ↔ trap**: "A longer sequence length is used during pre-training, but the length is fixed during downstream transfers." ↔ "A longer sequence length is used in both pre-training and downstream transfer."
- 한 줄: pre-training 때만 token 수(sequence length)를 늘리고 downstream에선 길이를 고정해. 그래도 detection이 좋아져.

### Take-aways (p.42)
- **Problem**: What is the lesson of the lecture?
- **Core idea**: "Self-supervised learning aims at scalable representation learning" / "Masked auto-encoders can serve as scalable vision learners" / "Exciting years ahead in this direction!" (p.42). p.43 "Next Week.. Self-supervised learning from masked video and audio.." is after the final exam (시험 범위 아님).
- **vs. previous / key difference**: The goal of SSL is not only "no labels" but "scalable": more data and bigger models should keep helping.
- **Keywords**: scalable representation learning, scalable vision learners
- **Definition ↔ trap**: "Masked auto-encoders can serve as scalable vision learners." ↔ "Masked auto-encoders work only for small models and small datasets."
- 한 줄: SSL의 목표는 scalable representation learning이고, MAE는 그걸 vision에서 해내는 단순한 방법이야.

## B. Must-know definitions & distinctions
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

## C. Question pool (23 questions)

### Q1 [T/F]
Self-supervised learning pre-trains representations without labels for downstream tasks, and one reason it is attractive is that it is scalable: it can use unlimited data to train unlimited-sized models.
**Answer**: True
- **Why (EN)**: Because no human labels are needed, the amount of training data is not limited by labeling cost, so both the data and the model can keep growing. This is how BERT and GPT-3 became successful in NLP.
- **해설**: "Pre-train representations without labels for downstream tasks" (p.4) / "Scalable: use unlimited data to train unlimited-sized models" / "Tremendously successful in NLP" (p.5).

### Q2 [T/F]
MAE belongs to the contrastive / Siamese family of self-supervised learning, because it compares two augmented views of the same image.
**Answer**: False
- **Why (EN)**: MAE is a reconstructive (auto-encoding) method: it masks the input image and reconstructs it, so the target is the image itself. Comparing two views $x'$ and $x''$ is the contrastive / Siamese approach, such as SimCLR.
- **Corrected (EN)**: MAE belongs to the reconstructive / auto-encoding family: it reconstructs the masked input image instead of comparing two views.
- **해설**: p.6: "Contrastive / Siamese" ($x\to x', x''$, 두 encoder 출력을 비교) [Chen et al., ICML 2020] ↔ "Reconstructive / Auto-Encoding" ($\hat x$ → 큰 encoder → 작은 decoder → $x$) [He et al., CVPR 2022]. 방향 주의: 모자(^)가 붙은 $\hat x$가 **입력**이고, 출력 쪽 $x$가 **복원 target**이야 ($\hat x$ = 가린 입력으로 읽는 건 해석). Siamese network 정의는 L03 p.8.

### Q3 [T/F]
In MAE, the encoder processes all patches, with mask tokens in place of the masked patches, and the decoder then reconstructs only the visible patches.
**Answer**: False
- **Why (EN)**: Two parts are wrong. The encoder sees only the visible patches; mask tokens are added after the encoder. The decoder takes all tokens (encoded visible tokens + mask tokens) and reconstructs the image, and the useful prediction is for the masked patches.
- **Corrected (EN)**: In MAE, the encoder processes only the visible patches, mask tokens are added after the encoder, and the decoder takes all tokens to reconstruct the masked patches.
- **해설**: "Encode visible patches" (p.10) → "Add mask tokens" (p.11) → "Reconstruct" (p.12). "Large encoder on visible tokens" / "Small decoder on all tokens" (p.25). (보충, 논문) loss는 masked patch에서만 계산해.

### Q4 [T/F]
BERT masks about 15% of the tokens, while MAE uses a much higher mask ratio of about 75%–80%.
**Answer**: True
- **Why (EN)**: For language, 15% masking already makes a challenging task. Images are different, and a high ratio around 75% is about optimal for MAE; this is one of its "BERT-unlike" design changes.
- **해설**: "BERT: 15% is enough to create a challenging task" / "MAE: a high ratio of 75% - 80% is about optima" (p.23, 원문 'optima'). (보충, 논문) 이미지는 이웃 patch로 빈칸을 쉽게 메울 수 있어서(redundancy) 많이 가려야 어려워져.

### Q5 [T/F]
Using a Vision Transformer as the backbone is one of the "BERT-unlike" design changes of MAE.
**Answer**: False
- **Why (EN)**: Using a Transformer is the BERT-like part, since BERT is also a Transformer on tokens. The BERT-unlike parts are the high mask ratio and the asymmetric encoder-decoder.
- **Corrected (EN)**: Using a Transformer (ViT) is the BERT-like part of MAE; the BERT-unlike changes are the high mask ratio (75%) and the encoder-decoder design.
- **해설**: 슬라이드 제목: "BERT-like: Transformers" (p.21–22) / "BERT-unlike: Mask Ratio" (p.23) / "BERT-unlike: Encoder-Decoder" (p.24–25).

### Q6 [T/F]
After MAE pre-training, the decoder is thrown away, and only the encoder is used for downstream tasks, with the full sequence of patches as input.
**Answer**: True
- **Why (EN)**: The decoder exists only to make the reconstruction task possible during pre-training. For downstream tasks there is no masking, so the encoder receives all patches and its output is used as the representation.
- **해설**: "After MAE pre-training, just throw away the decoder" / "Encoder is used for representations with full-sequence input" (p.26).

### Q7 [T/F]
Like BERT, MAE feeds mask tokens [M] into the encoder, because this gives the best linear probing accuracy.
**Answer**: False
- **Why (EN)**: MAE's encoder does not take mask tokens. Using [M] in the encoder (the BERT default) causes a big domain gap for linear probing (59.6 vs 73.5) and costs 3.3× more FLOPs.
- **Corrected (EN)**: Unlike BERT, MAE's encoder does not take mask tokens; [M] is added only before the decoder, which is better for linear probing and 3.3× cheaper.
- **해설**: "Encoder w/[M] is default in BERT" / "Big domain gap for linear probing" / "Pre-train sees 25% of the images only, while evaluation sees 100%" (p.31). 표: w/ [M] 84.2 / 59.6 / 3.3×, w/o [M] 84.9 / 73.5 / 1×.

### Q8 [T/F]
MAE uses a large encoder on the visible tokens and a small decoder on all tokens; this asymmetric design is very efficient when coupled with a high mask ratio (75%).
**Answer**: True
- **Why (EN)**: The expensive large encoder only processes the ~25% visible tokens, and only the small decoder processes the full set including mask tokens, so most of the computation is saved.
- **해설**: "Large encoder on visible tokens" / "Small decoder on all tokens" / "Projection layer to connect the two" / "Very efficient when coupled with high mask ratio (75%)" (p.25). "when coupled with"이 포인트야. 높은 mask 비율과 짝이어야 효율이 커.

### Q9 [T/F]
In the decoder size analysis, increasing the decoder depth changes fine-tuning accuracy much more than linear probing accuracy.
**Answer**: False
- **Why (EN)**: It is the opposite. From 1 to 8 decoder blocks, linear probing rises from 65.5 to 73.5, while fine-tuning stays around 84.8–84.9. Linear probing is much more sensitive to the decoder depth.
- **Corrected (EN)**: Increasing the decoder depth changes linear probing accuracy much more than fine-tuning accuracy.
- **해설**: p.29 Decoder depth 표: 1: 84.8/65.5 · 2: 84.9/70.0 · 4: 84.9/71.9 · **8: 84.9/73.5** · 12: 84.4/73.3. (표 숫자 문제, 방향만 기억해)

### Q10 [T/F]
MAE needs strong data augmentation such as color jittering to work well, just like Siamese (contrastive) methods.
**Answer**: False
- **Why (EN)**: MAE can work with minimal data augmentation: random-size cropping is the best setting, and adding color jitter even lowers accuracy. Augmentation is crucial for Siamese learning, because it creates the two views, but MAE's task comes from random masking.
- **Corrected (EN)**: MAE can work with minimal data augmentation (cropping only), while for Siamese learning augmentation is crucial.
- **해설**: "MAE can work with minimal data augmentation" (p.33) / "For Siamese learning, augmentation is crucial" (p.34). 표: none 84.0/65.7 · crop fixed 84.7/73.1 · **crop rand size 84.9/73.5** · crop + color jit 84.3/71.9. "no augmentation이 최고"도 아니야 (none은 lin 65.7).

### Q11 [T/F]
Among the reconstruction targets tested for MAE, per-patch normalized pixels (minus mean, divide by std) worked best, and the dVAE token target from DALL-E is expensive to compute.
**Answer**: True
- **Why (EN)**: Normalizing each patch by its own mean and std gave the best fine-tuning and linear probing accuracy. The dVAE token target needs a separate tokenizer from DALL-E, which is expensive, and it is not better on linear probing.
- **해설**: "Pixels with normalization: per-patch -- minus mean, divide by std" / "PCA: only low-frequency component is retained" / "dVAE token: from DALLE, expensive to compute" (p.32). 표: pixel w/o norm 84.9/73.5 · **pixel w/ norm 85.4/73.9** · PCA 84.6/72.3 · dVAE token 85.3/71.6.

### Q12 [T/F]
MAE needs no human labels during pre-training, because the target of the reconstruction task is the original image itself.
**Answer**: True
- **Why (EN)**: The masked patches are hidden from the model, and their original pixels become the target. The data provides its own supervision, so no annotation is needed.
- **해설**: "Pre-train representations without labels for downstream tasks" (p.4) / p.12 그림: decoder 출력을 "target"(원본 이미지)과 비교. 범위를 꿰는 질문 "target은 어디서 오나?"의 답: **가린 patch의 원래 pixel**.

### Q13 [T/F]
In the mask ratio analysis, linear probing accuracy keeps increasing up to 90% masking, so the highest mask ratio is always the best choice.
**Answer**: False
- **Why (EN)**: Linear probing peaks at 75% masking (73.5) and then drops (71.8 at 80%, 66.1 at 90%). Fine-tuning also drops at 90%. A high ratio around 75% is best, not the highest possible one.
- **Corrected (EN)**: Linear probing accuracy peaks around 75% masking and drops at higher ratios such as 90%.
- **해설**: p.30 그래프: lin 54.6 (10%) → … → **73.5 (75%)** → 71.8 (80%) → 66.1 (90%), ft 83.2 (10%) → **85.0 (60%)** → 84.9 (70·75%) → 84.5 (80%) → 83.0 (90%). "75% - 80% is about optima" (p.23). (표 숫자 문제, 모양만 기억해)

### Q14 [T/F]
MAE shows good scalability: fine-tuning accuracy keeps improving from ViT-B to ViT-L to ViT-H, and longer pre-training (up to 1600 epochs) still improves accuracy.
**Answer**: True
- **Why (EN)**: Bigger encoders (ViT-B → ViT-L → ViT-H) give higher accuracy using only ImageNet-1K, with a new state of the art of 87.8% on ImageNet-1K without extra data, and accuracy is still rising at 1600 epochs. Thanks to the efficient design, the wall-clock cost of long training stays reasonable.
- **해설**: p.36: ft 82.3 → 85.1, lin 57.3 → 75.1 (100 → 1600 epochs), "Wall-clock speed still efficient thanks to MAE design". p.37–38: ViT-B/16 → ViT-L/16 → ViT-H/14, "new SOTA on ImageNet-1K (no extra data): 87.8%" ← 그래프의 ViT-H/14 점은 약 86.9야. 87.8%는 박스에 따로 적힌 값이고 모델 표기가 없어 (보충, 논문: 448 해상도 ViT-H).

### Q15 [MCQ]
What is the decoder for in MAE?
(A) It extracts the features used for downstream tasks after pre-training.
(B) It reconstructs the image from the encoded visible tokens and the mask tokens during pre-training, and it is thrown away afterwards.
(C) It computes the similarity between two augmented views of the same image.
(D) It removes the mask tokens before the patches enter the encoder.
**Answer**: (B)
- **Why (EN)**: The decoder takes all tokens (encoded visible + mask tokens) and predicts the pixels, which makes the reconstruction task possible. It is small, used only in pre-training, and discarded before downstream use.
- **해설**: "Reconstruct" (p.12), "Small decoder on all tokens" (p.25), "just throw away the decoder" (p.26). (A)는 encoder의 역할이야. (C)는 Siamese (p.34). (D) mask token은 encoder **뒤**에 추가돼 (p.11).

### Q16 [MCQ]
What are the mask tokens [M] for in MAE?
(A) They are added after the encoder to mark the positions of the missing patches, so that the decoder can predict the pixels at those positions.
(B) They replace the masked patches at the encoder input, as in BERT.
(C) They are negative samples for a contrastive loss.
(D) They are class tokens used for linear probing.
**Answer**: (A)
- **Why (EN)**: The encoder only outputs tokens for visible patches, so the decoder needs placeholders for the missing ones. Each mask token marks a missing patch, and the decoder fills it in.
- **해설**: "Add mask tokens" (p.11), "Small decoder on all tokens" (p.25). (B)는 BERT 기본값이고 MAE에선 lin이 크게 떨어져 (p.31). (보충, 논문) mask token은 공유되는 학습 vector 하나고, 위치는 positional embedding으로 구별돼.

### Q17 [MCQ]
Which of the following is a "BERT-like" part of MAE rather than a "BERT-unlike" design change?
(A) A high mask ratio of about 75%
(B) A large encoder on visible tokens and a small decoder on all tokens
(C) A Transformer backbone (Vision Transformer) that works on patch tokens
(D) Not feeding mask tokens into the encoder
**Answer**: (C)
- **Why (EN)**: BERT is a Transformer over tokens, and MAE also uses a Transformer (ViT) over patch tokens. The mask ratio and the encoder-decoder (with no [M] in the encoder) are where MAE differs from BERT.
- **해설**: "BERT-like: Transformers" (p.21–22), "BERT-unlike: Mask Ratio" (p.23), "BERT-unlike: Encoder-Decoder" (p.24–25), "Encoder w/[M] is default in BERT" (p.31).

### Q18 [MCQ]
Why does MAE use a much higher mask ratio than BERT?
(A) A high mask ratio removes the need for a decoder.
(B) A high mask ratio gives more negative samples for the contrastive loss.
(C) For images, a much higher ratio (~75%) is needed to make the task challenging, while 15% is enough for language; a high ratio also lets the large encoder process only ~25% of the patches.
(D) BERT's 15% would make the encoder too slow for images.
**Answer**: (C)
- **Why (EN)**: For language, 15% is enough to make a challenging task, but images need about 75% masking. Because the encoder only sees visible patches, a high ratio also makes pre-training very efficient.
- **해설**: "BERT: 15% is enough to create a challenging task" / "MAE: a high ratio of 75% - 80% is about optima" (p.23), "Very efficient when coupled with high mask ratio (75%)" (p.25). 슬라이드 논리: mask ratio의 목적은 "challenging task"를 만드는 거고, 언어는 15%로 충분하지만 MAE(이미지)는 75–80%가 최적이야 → 이미지는 15%론 충분히 어렵지 않다는 뜻으로 읽혀 (해석). **왜** 이미지가 더 쉬운지는 슬라이드에 없어 (보충, 논문: 이미지는 공간적으로 중복(redundancy)이 커서 조금만 가리면 이웃 patch로 쉽게 메워져).

### Q19 [MCQ]
In the MAE experiments, what does "lin" (linear probing) measure?
(A) Accuracy after end-to-end fine-tuning with MAE as an initialization
(B) Accuracy of a single classifier trained on top of frozen encoder features
(C) The reconstruction error of the decoder
(D) Accuracy of a linear decoder that replaces the Transformer decoder
**Answer**: (B)
- **Why (EN)**: In linear probing, the encoder is frozen and only one linear classifier is trained, so the score shows how good the pre-trained features are by themselves. Fine-tuning ("ft") updates the whole encoder.
- **해설**: "'ft': end-to-end tuning with MAE as an initialization" / "'lin': linear probing, a single classifier on top of frozen encoder features" (p.28). L02 p.48의 "linear classifiers on fixed features"와 같은 평가야.

### Q20 [MCQ]
Which is NOT a finding of the MAE analysis on the slides?
(A) Not using mask tokens in the encoder is both more accurate and cheaper (3.3× fewer FLOPs).
(B) Per-patch normalized pixels work better as the reconstruction target than raw pixels.
(C) MAE can work with minimal data augmentation.
(D) The decoder must be as wide as the encoder (1024-dim) to get the best results.
**Answer**: (D)
- **Why (EN)**: A 512-dim decoder gives the best result (84.9 / 73.5), and a 1024-dim decoder is not better (84.3 / 73.1). The decoder can be much smaller than the encoder.
- **해설**: (A) p.31, (B) p.32, (C) p.33. (D)는 p.29 decoder width 표와 반대야. 기본 decoder = 512-dim (p.28 "512-dim decoder").

### Q21 [MCQ]
Why is augmentation crucial for Siamese learning, while MAE can work with minimal augmentation?
(A) Siamese learning needs two different views of the same image, which are made by augmentation; MAE's task comes from random masking of a single image.
(B) MAE uses human labels, so it does not need augmentation.
(C) Siamese networks do not share weights, so augmentation is needed to align them.
(D) MAE's encoder is larger, so augmentation would overfit.
**Answer**: (A)
- **Why (EN)**: In Siamese learning, the two views $x_1$ and $x_2$ come from augmentation, so without strong augmentation the task becomes trivial. MAE creates its task by hiding random patches, so cropping alone is enough.
- **해설**: "MAE can work with minimal data augmentation" / "For Siamese learning, augmentation is crucial" (p.33–34). p.34 그림의 두 encoder는 "weight sharing"이야 → (C) 틀림. (보충, 논문) random masking이 매 iteration 새 task를 만들어서 augmentation 역할을 해.

### Q22 [MCQ]
What is the main message of the "Sequence Length" slide (Hu et al.)?
(A) A longer sequence length is used in both pre-training and downstream transfer.
(B) The sequence length is shortened during pre-training to save compute and lengthened at transfer.
(C) The sequence length only changes the decoder, not the encoder.
(D) A longer sequence length is used during pre-training, but the length is fixed during downstream transfers.
**Answer**: (D)
- **Why (EN)**: The model sees more tokens per image during pre-training, which improves COCO detection, while the downstream input length stays fixed, so transfer does not become more expensive.
- **해설**: "Longer sequence length during pre-training, but fixed length during downstream transfers" (p.41). 그래프는 COCO box AP vs pre-training sequence length L. ViT-L은 L이 길수록 올라가고(ImageNet-1K pre-training에선 800 근처부터 평평), ViT-B는 올라가다 끝에서 조금 내려가.

### Q23 [MCQ]
Why is MAE pre-training still efficient in wall-clock time, even when it is trained for many epochs with a large model?
(A) MAE uses a momentum encoder instead of backpropagation.
(B) The large encoder processes only the visible tokens (~25% with a 75% mask ratio), and only the small decoder processes all tokens.
(C) MAE does not use a Transformer.
(D) MAE trains on fewer images than supervised learning.
**Answer**: (B)
- **Why (EN)**: The cost of a Transformer grows with the number of tokens, and the expensive large encoder sees only a quarter of them. The decoder that sees all tokens is small, so the total cost per iteration is low.
- **해설**: "Large encoder on visible tokens" / "Small decoder on all tokens" / "Very efficient when coupled with high mask ratio (75%)" (p.25), "Wall-clock speed still efficient thanks to MAE design" (p.36). [M]을 encoder에 넣으면 3.3× FLOPs (p.31).

## D. Fill-in-the-blank pool (11 questions)

### F1 [Blank]
Self-supervised learning: Pre-train representations without (1) ______ for (2) ______ tasks.
**Answer**: (1) labels (2) downstream — p.4.

### F2 [Blank]
How MAE works: Random (1) ______ → Encode (2) ______ patches → Add (3) ______ tokens → (4) ______
**Answer**: (1) masking (2) visible (3) mask (4) Reconstruct (accept: reconstruction) — p.9–12.

### F3 [Blank]
BERT: (1) ______% is enough to create a challenging task. MAE: a high ratio of (2) ______ is about optima.
**Answer**: (1) 15 (2) 75% - 80% (accept: 75%) — p.23.

### F4 [Blank]
MAE: Large (1) ______ on visible tokens. Small (2) ______ on all tokens. (3) ______ layer to connect the two. Very efficient when coupled with high (4) ______ (75%).
**Answer**: (1) encoder (2) decoder (3) Projection (4) mask ratio — p.25.

### F5 [Blank]
After MAE pre-training, just throw away the (1) ______. The (2) ______ is used for representations with (3) ______ input.
**Answer**: (1) decoder (2) encoder (3) full-sequence (accept: full sequence, all patches, unmasked) — p.26.

### F6 [Blank]
Reconstruction target — Pixels with normalization: per-patch, minus (1) ______, divide by (2) ______. PCA: only (3) ______-frequency component is retained. dVAE token: from DALLE, (4) ______ to compute.
**Answer**: (1) mean (2) std (accept: standard deviation) (3) low (4) expensive — p.32.

### F7 [Blank + process]
Fill in the blank, and explain what this code does in 2–3 sentences.
```python
N, L, D = x.shape                                    # patch tokens: [N, L, D], e.g. L = 196
len_keep = int(L * (1 - ______))                     # 0.75 -> keep 49 of 196
noise = torch.rand(N, L)                             # one random number per patch
ids_shuffle = torch.argsort(noise, dim=1)            # random order of patches
ids_restore = torch.argsort(ids_shuffle, dim=1)      # to undo the shuffle later
ids_keep = ids_shuffle[:, :len_keep]
x_visible = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
```
**Answer**: mask_ratio (accept: 0.75)
- **Process (EN)**: Each patch gets a random number, and sorting these numbers gives a random order of patches. Only the first `len_keep` patches in that order are kept as the visible patches, so with mask_ratio = 0.75 only 25% of the patches go into the encoder. `ids_restore` is saved so that the decoder side can put every token back in its original position.
- **해설**: "Random masking" (p.9), "Large encoder on visible tokens" (p.25). (보충, 논문) shuffle → 앞부분만 keep → 나중에 unshuffle 하는 방식이 원 구현이야. 196 = 224×224 이미지를 16×16 patch로 자른 14×14 (설명용 숫자).

### F8 [Blank + process]
Fill in the blank, and explain what this code does in 2–3 sentences.
```python
h = encoder(x_visible)                                 # [N, len_keep, D_enc], visible tokens only
h = proj(h)                                            # projection layer: D_enc -> D_dec
mask_tokens = mask_token.expand(N, L - len_keep, -1)   # one shared learned vector
h = torch.cat([h, mask_tokens], dim=1)                 # [N, L, D_dec]
h = torch.gather(h, 1, ______.unsqueeze(-1).expand(-1, -1, h.shape[2]))   # unshuffle
pred = decoder(h + dec_pos_embed)                      # predict pixels of every patch
```
**Answer**: ids_restore
- **Process (EN)**: The large encoder runs only on the visible tokens, and a projection layer maps them to the decoder's smaller width. Mask tokens are appended for the missing patches, and the sequence is unshuffled with `ids_restore` so that each token is back at its original patch position. After adding positional embeddings, the small decoder predicts the pixels of all patches.
- **해설**: "Add mask tokens" (p.11), "Small decoder on all tokens" / "Projection layer to connect the two" (p.25). (보충, 논문) mask token은 공유되는 학습 vector 하나라서 위치 구별은 `dec_pos_embed`가 해. 빈칸을 `ids_shuffle`로 쓰면 틀려 (그건 섞는 방향이야).

### F9 [Blank + process]
Fill in the blank, and explain what this code does in 2–3 sentences.
```python
target = patchify(imgs)                                # [N, L, p*p*3]
mean = target.mean(dim=-1, keepdim=True)
var = target.var(dim=-1, keepdim=True)
target = (target - mean) / (var + 1e-6) ** 0.5         # per-patch normalization
loss = ((pred - target) ** 2).mean(dim=-1)             # [N, L], MSE per patch
loss = (loss * ______).sum() / mask.sum()              # mask: 1 = removed, 0 = visible
```
**Answer**: mask
- **Process (EN)**: The original image is cut into patches, and each patch is normalized by its own mean and standard deviation to make the target. The squared error is averaged inside each patch, and multiplying by the binary mask keeps only the removed patches, so the loss is the average MSE over the masked patches. Predictions at visible positions get no gradient.
- **해설**: "Pixels with normalization: per-patch -- minus mean, divide by std" (p.32). (보충, 논문) MSE를 masked patch에서만 계산해. 보이는 patch는 그냥 베끼면 되니까 학습 신호가 안 돼. L02 Context Encoder의 $\hat M\odot(\cdot)$도 같은 생각이야 (L02 p.25).

### F10 [Blank + process]
Fill in the blank, and explain what this code does in 2–3 sentences.
```python
encoder.eval()                                   # pre-trained MAE encoder, decoder already dropped
with torch.______():
    feats = encoder(imgs).mean(dim=1)            # full sequence, no masking; pooled features
logits = linear_head(feats)                      # a single classifier
loss = F.cross_entropy(logits, labels)
loss.backward(); opt.step()                      # only linear_head is updated
```
**Answer**: no_grad (accept: `no_grad` 하나만. `encoder.requires_grad_(False)`나 `feats.detach()`도 frozen 효과는 같지만 `torch.______()` 자리에 들어가지 않는 다른 구현이야. `inference_mode`는 안 돼 — inference tensor는 뒤의 linear head backward에 못 써서 RuntimeError가 나)
- **Process (EN)**: This is linear probing: the decoder is thrown away, and the frozen encoder receives the full, unmasked sequence of patches. Its features are computed without gradients, and only a single linear classifier on top is trained with labels, so the score shows the quality of the frozen features. In fine-tuning, the encoder would also be updated end-to-end.
- **해설**: "'lin': linear probing, a single classifier on top of frozen encoder features" (p.28), "just throw away the decoder" / "full-sequence input" (p.26). (보충) mean pooling은 단순화한 거야. 원 구현은 class token 등을 써.

### F11 [Blank]
Analysis: Mask Token [M] in Encoder — Encoder w/[M] is default in (1) ______. Big domain gap for (2) ______ probing. Pre-train sees (3) ______% of the images only, while evaluation sees 100%.
**Answer**: (1) BERT (2) linear (3) 25 — p.31. w/ [M]: 84.2 / 59.6 / 3.3× FLOPs, w/o [M]: 84.9 / 73.5 / 1×.

## E. Component roles

"Without it" 열은 슬라이드 설명과 표에서 이어지는 해석이야. 슬라이드 문장 그대로는 아니야.

| Part | What is it for? | Without it | Page |
|---|---|---|---|
| Random masking | It hides a random subset of patches, so that the hidden pixels become a free target and the model must use the visible context. | There is no task: the model could just copy the input. | p.9 |
| High mask ratio (75%) | It makes the reconstruction task challenging for images and lets the encoder process only ~25% of the patches. | With 15% (BERT-like), the task is too easy and the encoder is much more expensive (interpretation; p.30 lin 54.6 at 10%). | p.23, 25, 30 |
| Patch tokens (ViT) | Non-overlapping patches become tokens, so a masked patch can simply be removed from the sequence. | A CNN mixes neighboring pixels with overlapping filters, so removing a patch is awkward (interpretation). | p.21 |
| Large encoder (visible only) | It learns the representation that we keep for downstream tasks. | — (it is the part we want) | p.25–26 |
| Mask token [M] | It marks the position of each missing patch for the decoder. | The decoder would not know where to put the missing patches. | p.11 |
| [M] only in the decoder (not in the encoder) | It avoids the train/evaluation gap and saves computation. | Encoder w/ [M]: lin 59.6 instead of 73.5, 3.3× FLOPs. | p.31 |
| Projection layer | It connects the two (p.25); since the encoder is 1024-dim and the decoder 512-dim (p.28–29), it maps the encoder width to the decoder width (interpretation). | The two parts could not have different sizes. | p.25 |
| Small decoder (all tokens) | It reconstructs the pixels of the full image during pre-training. | No reconstruction, so no training signal. It is not needed after pre-training. | p.12, 25–26 |
| Positional embedding (보충) | It tells the transformer where each token (including each identical mask token) is in the image. | All mask tokens would look the same, so the decoder could not tell which patch to predict (interpretation). | p.21 (ViT figure), 보충 |
| Per-patch normalized pixel target | It subtracts each patch's mean and divides by its std (p.32); best on ft and lin. (보충) This removes local brightness/contrast offsets. | Raw pixels: 84.9 / 73.5 instead of 85.4 / 73.9. | p.32 |
| Loss on masked patches only (보충) | It trains the model on what it could not see. | Visible patches can be copied from the input, so they add little to learning (보충: the paper reports slightly lower accuracy when the loss also covers visible patches). | 보충 (논문) |
| Throwing away the decoder | It keeps only the encoder for downstream tasks, used with full-sequence input. | — | p.26 |
| Linear probing (lin) | It checks the quality of the frozen features with a single classifier. | Only ft would be measured, which can hide weak features because the whole encoder is retrained (interpretation). | p.28 |
| Fine-tuning (ft) | It uses MAE as the initialization and trains end-to-end for the best final accuracy. | — | p.28 |
| Minimal augmentation (random-size crop) | It is enough for MAE because random masking already creates the task. | none: lin 65.7; adding color jitter: 84.3 / 71.9 (worse). | p.33 |
| Augmentation in Siamese learning | It creates the two views $x_1$, $x_2$ whose similarity is learned. | No different views → the task is trivial ("augmentation is crucial"). | p.34 |

## F. Pipelines

"Target comes from"와 "Gradient goes to" 줄은 슬라이드 문장이 아니라 해석이야.

**MAE pre-training** (p.9–12, 25)
1. Split the image into non-overlapping patches and randomly mask about 75% of them.
2. The large encoder (ViT) processes only the visible patches.
3. A projection layer maps the encoded tokens to the decoder width, and mask tokens are added at the positions of the missing patches.
4. The small decoder processes all tokens and predicts the pixels of every patch.
5. (보충, 논문) The MSE between the prediction and the per-patch normalized original pixels is computed on the masked patches only, and both encoder and decoder are updated.
- **Target comes from**: the original pixels of the masked patches (the image itself, no label).
- **Gradient goes to**: the encoder (including the patch and position embedding), the projection layer, the mask token, and the decoder.

**MAE downstream** (p.26, 28)
1. Throw away the decoder.
2. Feed the full sequence of patches (no masking) into the encoder.
3. ft: train the whole encoder end-to-end with labels, starting from the MAE weights. / lin: freeze the encoder and train a single linear classifier on its features.
- **Target comes from**: human labels of the downstream task.
- **Gradient goes to**: the encoder + head (ft), or only the linear classifier (lin).

**BERT (contrast)** (p.23–24)
1. Mask 15% of the word tokens (shown as [MASK], p.23–24).
2. The encoder processes all tokens, including [MASK] ("encoder-only pre-training").
3. The encoder output at the masked positions predicts the missing words.
- **Target comes from**: the original words at the masked positions.
- **Gradient goes to**: the encoder (there is no separate decoder).

**Siamese / contrastive (contrast)** (p.6, 34)
1. Make two augmented views $x_1$, $x_2$ of the same image.
2. Pass both through weight-sharing encoders to get $p_1$, $p_2$.
3. Train the outputs to be similar (L04: and different from other images, for contrastive losses).
- **Target comes from**: the other view of the same image (for contrastive losses, other images in the batch act as negatives).
- **Gradient goes to**: the shared encoder (and the projection head $g$ in SimCLR, L04 p.24–25); in stop-gradient methods such as BYOL, only one branch receives it (L04 p.30–34).
