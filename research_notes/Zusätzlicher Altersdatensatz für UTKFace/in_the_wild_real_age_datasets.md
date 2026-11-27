# In-the-wild face datasets with age labels as additional training data for UTKFace (status: 27.11.2026)

Scope: APPA-REAL, AgeDB, LAGENDA (MiVOLO), IMDB-WIKI and cleaned variants (IMDB-Clean, EM-CNN-cleaned labels), CACD, plus newer 2022-2026 datasets. Goal: pick one to add to the UTKFace training split (val/test unchanged) to reduce the error for 40+ and especially 60+.
Verification note: all project pages listed below were fetched on 27.11.2026 and were online. Where a download itself was tested, this is stated. Numbers marked "computed" were calculated by the researcher from the official annotation files on 27.11.2026.

## 1. Size, identities, age range and share of 40+ / 60+ images

### Takeaway
IMDB-Clean is the only candidate that gives large absolute numbers of older, real-age faces: about 106k images aged 40+ and about 17.9k aged 60+ (computed from the official CSVs), but only 6.3 % of it is 60+. LAGENDA is balanced in 5-year bins up to about 65. AgeDB (16,488 images, 1-101 years) and APPA-REAL (7,591 images, 0-95) are small. CACD stops at 62, so it adds almost nothing for 60+.

### Cited Findings
**IMDB-Clean (cleaned IMDB part of IMDB-WIKI, 2021)**
- Paper: 287,683 images of 7,046 subjects, ages 0-97, split into "three subject-independent sets". — [FP-Age paper, Lin et al., arXiv 2106.11145](https://arxiv.org/abs/2106.11145)
- MiVOLO uses the original split: 183,886 train, 45,971 val, 56,086 test images. — [MiVOLO paper, arXiv 2307.04616](https://arxiv.org/abs/2307.04616)
- Computed from the official CSVs (imdb_train_new.csv, imdb_valid_new.csv, imdb_test_new.csv): 183,887 / 45,972 / 56,087 rows = 285,946 images, 7,041 distinct IMDB person IDs, ages 1-95. — [imdb-clean csvs on GitHub](https://github.com/yiminglin-ai/imdb-clean/tree/master/csvs)
- Computed age distribution, all splits: 0-9: 789 (0.3 %), 10-19: 14,166 (5.0 %), 20-29: 69,660 (24.4 %), 30-39: 95,029 (33.2 %), 40-49: 61,318 (21.4 %), 50-59: 27,112 (9.5 %), 60-69: 12,504 (4.4 %), 70-79: 4,351 (1.5 %), 80-89: 943 (0.3 %), 90+: 74. So 40+ = 106,302 (37.2 %), 60+ = 17,872 (6.3 %), 70+ = 5,368 (1.9 %), 80+ = 1,017 (0.4 %). — [imdb-clean csvs](https://github.com/yiminglin-ai/imdb-clean/tree/master/csvs)
- Computed, train split only: 40+ = 67,756 (36.8 %), 60+ = 11,088 (6.0 %), 70+ = 3,061, 80+ = 589; the 60+ train images come from only 830 distinct persons. — [imdb-clean csvs](https://github.com/yiminglin-ai/imdb-clean/tree/master/csvs)
- Small count mismatch: paper 287,683 images / 7,046 IDs vs. CSVs 285,946 / 7,041 vs. MiVOLO 285,943 (off by one per split). — [FP-Age](https://arxiv.org/abs/2106.11145); [MiVOLO](https://arxiv.org/abs/2307.04616); [csvs](https://github.com/yiminglin-ai/imdb-clean/tree/master/csvs)

**IMDB-WIKI (original, 2015)**
- IMDB: 460,723 face images of 20,284 celebrities; Wikipedia: 62,328 images; total 523,051. — [IMDB-WIKI project page (ETH)](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/)

**LAGENDA (MiVOLO, 2023)**
- Public benchmark: 67,159 images from the Open Images Dataset with 84,192 persons (41,457 male, 42,735 female), ages 0-95. — [LAGENDA page](https://wildchlamydia.github.io/lagenda/); [MiVOLO paper](https://arxiv.org/abs/2307.04616)
- "Near perfect balance for all ages up to ~65 years, achieved by balancing ages and genders within each age group with a step of 5." — [LAGENDA page](https://wildchlamydia.github.io/lagenda/)
- The paper says there are "still imbalances in some ranges on the far right due to the difficulty in finding samples for these ages" and "a lack of data in the higher age ranges, particularly around 80 years and beyond"; the 80+ range is the largest contributor to their MAE. — [MiVOLO paper](https://arxiv.org/abs/2307.04616)
- The roughly 500,000-image "LAGENDA trainset" is proprietary ("we cannot make this data publicly available"); only the benchmark is public. — [MiVOLO paper](https://arxiv.org/abs/2307.04616)

**AgeDB (2017)**
- 16,488 images of 568 famous people (actors, writers, scientists, politicians), on average 29 images per subject, min age 1, max 101, "average age range for each subject is 50.3 years". — [AgeDB paper, CVPRW 2017](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w33/papers/Moschoglou_AgeDB_The_First_CVPR_2017_paper.pdf)
- Same counts (16,488 images, 568 subjects, 1-101) in a 2026 benchmark table. — [Petrucci et al., arXiv 2605.29230](https://arxiv.org/html/2605.29230)

**APPA-REAL / CLAP2016 (2017)**
- 7,591 images with real and apparent age; split train 4,113 / val 1,500 / test 1,978. — [ChaLearn APPA-REAL page](https://chalearnlap.cvc.uab.es/dataset/26/description/)
- About 7,000 subjects, age range 0-95. — [Petrucci et al. 2026, Table 1](https://arxiv.org/html/2605.29230)
- Paplham & Franc describe CLAP2016 as "relatively small, consisting of fewer than 8000 images". — [Paplham & Franc, CVPR 2024, arXiv 2307.04570v3](https://arxiv.org/html/2307.04570v3)

**CACD (2014)**
- 163,446 images of 2,000 celebrities, "age ranging from 16 to 62". — [CACD/CARC project page](https://bcsiriuschen.github.io/CARC/)
- FP-Age gives 14-62 for CACD. — [FP-Age](https://arxiv.org/abs/2106.11145); 16-62 in [Petrucci et al. 2026](https://arxiv.org/html/2605.29230)

**Other / newer datasets found**
- KANFace (2020): 41,036 in-the-wild images of 1,045 subjects, ages 0-100; FP-Age uses it only as a test set because no splits are provided. — [FP-Age](https://arxiv.org/abs/2106.11145)
- MORPH: 55,134 mugshot images of 13,617 subjects, 16-77, "not an in-the-wild dataset". — [FP-Age](https://arxiv.org/abs/2106.11145)
- AFAD: 165,501 images, ages 15-40, mainly Asian. — [Petrucci et al. 2026](https://arxiv.org/html/2605.29230); [Paplham & Franc](https://arxiv.org/html/2307.04570v3)
- IMDb-AGC (2025, SSRN preprint): 8,000 real-world images, apparent age 2-100, gender and 60 clothing labels (from search snippet, not read in full). — [SSRN 5343501](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5343501)
- ASWIFT-20k (2025): a 20k-image in-the-wild test set aimed at adult vs. non-adult detection (from search snippet). — [arXiv 2506.10689](https://web3.arxiv.org/pdf/2506.10689)
- Petrucci et al. (2026) build a benchmark over six existing datasets and explicitly "add no new collection"; in their setup 60+ is an unseen validation group, and AFAD and MORPH contribute only 154 and 338 samples to it. — [arXiv 2605.29230](https://arxiv.org/html/2605.29230)
- A study of 92 AI datasets found older adults strongly under-represented: only five documented including people over 65 and only one included the oldest-old (from search snippet). — [arXiv 2103.09058](https://ar5iv.labs.arxiv.org/html/2103.09058)

### Inferences
- In absolute numbers of 60+ images, IMDB-Clean (about 11k in its train split, about 17.9k in all splits) is by far the largest public source. All of it can be used as extra training data, because UTKFace val/test are unaffected by IMDB's own split.
- LAGENDA has 13 bins of 5 years between 0 and 65. If those bins are roughly equal, about 5/13 (around 38 %) of persons fall in 40-64 plus a smaller tail above 65. This is a rough estimate, not a published number. LAGENDA's relative share of 40-65 is therefore likely much higher than in UTKFace or IMDB-Clean, but its 70+/80+ tail is thin.
- AgeDB's age range (1-101) and a mean per-subject age span of 50 years suggest many older images, but no histogram counts were found (see Gaps).
- CACD is unsuitable for the 60+ goal: its maximum age is 62.
- No new (2022-2026), public, in-the-wild dataset with chronological age labels was found. LAGENDA (2023) is the only large new public dataset, and its labels are crowd-sourced estimates (see section 2).

### Gaps
- Exact 40+/60+ counts for AgeDB, APPA-REAL, CACD and LAGENDA: the papers show only plots (AgeDB scatter plot, LAGENDA Fig. 3, IMDB-Clean Fig. 4). Downloading the LAGENDA annotation CSV to count failed (Google Drive "Quota exceeded", 27.11.2026). The AgeDB statistics query on the Hugging Face viewer API failed.
- One search snippet claims APPA-REAL training data is "strongly imbalanced, with a high concentration of samples in the 20-40 age range", but the exact source page was not verified.
- RSFAD (85,044 surveillance-camera faces, IEEE) turned up in search, but its label type, age range and access could not be verified: [IEEE 9667040](https://ieeexplore.ieee.org/document/9667040/).

## 2. Label type: real vs. apparent age, how labels were obtained, label noise

### Takeaway
AgeDB (manually verified captions) has the cleanest real-age labels. IMDB-Clean has real ages computed from birth date and photo year, with faces cleaned by clustering, so some timestamp noise remains. APPA-REAL has both real age and about 38 apparent-age votes per image. LAGENDA has no ground-truth age: its labels are averaged estimates from human annotators. CACD's labels are rough and its authors advise against using it for age estimation. UTKFace itself has DEX-estimated, human-checked labels, which matters for how the datasets fit together.

### Cited Findings
- **IMDB-WIKI**: age = photo timestamp minus date of birth, assuming the photo was taken mid-year; authors "can not vouch for the accuracy of the assigned age information"; timestamps can be wrong; many IMDB images are movie stills from films with long production times. — [IMDB-WIKI page](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/)
- **IMDB-WIKI noise source**: a weak face detector was used and, when several faces were present, the highest-scoring one was taken; this detector "is biased towards large, frontal, middle-aged faces" and fails on in-the-wild image quality. — [FP-Age](https://arxiv.org/abs/2106.11145)
- **IMDB-Clean cleaning**: S3FD detects all faces, FAN-Face embeds them, and constrained DBSCAN (cannot-link for faces in the same image) runs repeatedly with random order. The largest cluster is taken as the subject, 528 ambiguous cases are checked manually, and a final manual pass removes "obvious mistakes caused by incorrect timestamps". The WIKI subset is not cleaned. — [FP-Age](https://arxiv.org/abs/2106.11145)
- Earlier IMDB-WIKI cleaning efforts relied on simple heuristics or on human apparent-age ratings, which FP-Age considers error-prone. — [FP-Age](https://arxiv.org/abs/2106.11145)
- **Second cleaned variant (EM-CNN labels)**: Paplham & Franc compared EM-CNN-cleaned labels (Franc & Cech) with FP-Age (IMDB-Clean) labels for IMDB-WIKI pretraining: overall MAE 6.28 vs. 6.36, IMDB test MAE 4.90 vs. 5.15; they chose EM-CNN. — [Paplham & Franc, arXiv 2307.04570v3](https://arxiv.org/html/2307.04570v3)
- **Training on cleaned vs. raw IMDB matters**: tested on KANFace, DEX trained on IMDB-Clean reaches MAE 7.91 vs. 11.70 when trained on 300k raw IMDB-WIKI images and 11.90 when trained on CACD. DLDL-V2: 8.05 / 11.46 / 10.88. — [FP-Age, Table VII](https://arxiv.org/abs/2106.11145)
- **AgeDB**: images found manually through Google Images; only images whose caption explicitly states the exact age were kept; "noise-free identity, gender and accurate to the year age labels". — [AgeDB paper](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w33/papers/Moschoglou_AgeDB_The_First_CVPR_2017_paper.pdf)
- Paplham & Franc list AgeDB age as "year taken minus year of birth"; Petrucci et al. label AgeDB "Verified". — [Paplham & Franc](https://arxiv.org/html/2307.04570v3); [Petrucci et al.](https://arxiv.org/html/2605.29230)
- **APPA-REAL**: real and apparent labels collected via a crowd-sourcing app based on the Facebook API, data from the AgeGuess platform and Amazon Mechanical Turk; about 250,000 apparent-age votes in total. — [Clapes et al., CVPRW 2018](https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w48/Clapes_From_Apparent_to_CVPR_2018_paper.pdf)
- About 38 votes per image on average; the standard error of the mean apparent age is 0.3; per-image CSVs give the number of ratings, mean and SD of apparent age, and the real age. — [ChaLearn APPA-REAL page](https://chalearnlap.cvc.uab.es/dataset/26/description/)
- In APPA-REAL, apparent age tends to overestimate real age in [10,30) and underestimate it in [30,100]. — [Clapes et al. 2018](https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w48/Clapes_From_Apparent_to_CVPR_2018_paper.pdf)
- **LAGENDA**: "The images do not have any ground truth labels, and the answers have been manually created by human annotators." — [LAGENDA page](https://wildchlamydia.github.io/lagenda/)
- LAGENDA annotation process: crowd-sourced with 10 votes per image. Annotators needed training and an exam, and hidden honeypots came from IMDB-clean (real ages, 3,000 samples); users with CS@3 below 20 % were banned. Votes were aggregated by an exponentially weighted mean based on each user's honeypot MAE, giving MAE 3.47 / CS@5 74.31 % on honeypots (plain mean: 4.77). — [MiVOLO paper](https://arxiv.org/abs/2307.04616)
- **CACD**: age = photo year (search query "name + year 2004-2013") minus birth year; "year labels are rough" and the authors "do not recommend" CACD for age estimation; noisy images were removed manually only for celebrities with rank ≤ 5. — [CACD page](https://bcsiriuschen.github.io/CARC/)
- Paplham & Franc: CACD2000 "has noisy training annotations and is not intended for age estimation". — [Paplham & Franc](https://arxiv.org/html/2307.04570v3)
- **UTKFace itself**: "The ground truth of age, gender and race are estimated through the DEX algorithm and double checked by a human annotator." — [UTKFace page](https://susanqq.github.io/UTKFace/)
- Petrucci et al. call UTKFace labels "Estimated" and "never checked". This contradicts the UTKFace page's "double checked" claim. — [Petrucci et al.](https://arxiv.org/html/2605.29230) vs. [UTKFace page](https://susanqq.github.io/UTKFace/)
- DEX (the UTKFace labeller) was trained on IMDB-WIKI. — [IMDB-WIKI page, citation of Rothe et al. IJCV 2018 / ICCVW 2015](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/)

### Inferences
- UTKFace "ground truth" is closer to a model-plus-human estimate than to strictly chronological age. Adding chronological-age data (IMDB-Clean, AgeDB) therefore mixes two label conventions. The gain measured on UTKFace val/test may be smaller than the gain on real webcam users, or slightly negative in some age groups. This is plausible but untested.
- LAGENDA labels are effectively apparent age, defined as a weighted crowd estimate. With a human-level MAE of about 3.5 they are reasonably accurate, but the paper and Clapes et al. both report systematic human under/over-estimation by age. LAGENDA should be described as "crowd-annotated age", not "real age", in the paper/poster.
- For a "real/chronological age" requirement, the ranking by label quality is AgeDB > APPA-REAL (real-age field) > IMDB-Clean > CACD. LAGENDA does not meet that requirement.

### Gaps
- How APPA-REAL's real age was originally obtained (for example, self-reported by uploaders on AgeGuess) is not stated on the fetched pages; only the collection channels are named.
- No quantitative residual-noise estimate for IMDB-Clean labels was found (for example, the fraction of wrong timestamps).

## 3. License and access as of November 2026 (links, request process, restrictions, mirrors)

### Takeaway
All five project pages were online on 27.11.2026 and none showed a withdrawal notice. Access ranges from open (LAGENDA under CC BY 2.0, IMDB-Clean annotations under MIT, APPA-REAL and CACD direct downloads) to email-gated (AgeDB zip password). All except LAGENDA are restricted to academic, non-commercial research. The only Hugging Face mirror found (AgeDB) is an unofficial re-upload that conflicts with AgeDB's no-redistribution terms.

### Cited Findings
- **IMDB-WIKI**: "made available for academic research purpose only"; copyright with the original owners, who can request removal; no withdrawal notice on the page (checked 27.11.2026). — [IMDB-WIKI page](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/)
- **IMDB-Clean**: annotations under the MIT license; the images come from IMDB-WIKI and the authors "do not own any of these images", pointing to IMDB-WIKI for image licensing. The CSVs were downloadable from GitHub on 27.11.2026 (tested). — [imdb-clean GitHub](https://github.com/yiminglin-ai/imdb-clean)
- IMDB-Clean has a DOI metadata entry at TIB: 10.57702/ecp8jpiw. — [TIB entry](https://service.tib.eu/ldmservice/dataset/imdb-clean)
- **AgeDB**: "available for non-commercial research purposes only". Annotations and derived data may not be used commercially, further copied, published or distributed; copies are allowed only for internal use at a single site. "We reserve the right to terminate your access to the dataset at any time." — [iBUG AgeDB page](https://ibug.doc.ic.ac.uk/resources/agedb/)
- AgeDB access: download a zip from a Dropbox link on the page; the zip password is requested by email from s.moschoglou at imperial.ac.uk; no form is mentioned. — [iBUG AgeDB page](https://ibug.doc.ic.ac.uk/resources/agedb/)
- **AgeDB Hugging Face copy**: the repo "Mohammadjamalmaamo/agedb" is "Duplicated from marcelohaps/agedb", has 16,488 rows and 183 MB, license tag "other", no affiliation with the authors, and the card says "Check the original dataset terms before publishing or redistributing it." — [HF dataset page](https://huggingface.co/datasets/Mohammadjamalmaamo/agedb)
- **APPA-REAL**: the full dataset is a zip with a direct download link and no registration mentioned. The old page is marked deprecated and points to lap.chalearn.eu. No license text appears on the page. — [ChaLearn APPA-REAL page](https://chalearnlap.cvc.uab.es/dataset/26/description/)
- **CACD**: "made available for academic research purpose only"; copyright with the original owners, who can request removal; direct downloads are listed. — [CACD page](https://bcsiriuschen.github.io/CARC/)
- **LAGENDA**: the page states "The license for this dataset is CC 2.0. Do whatever you want, just remember to cite us." It links to CC BY 2.0. Images and annotations are separate Google Drive files with no request form. — [LAGENDA page](https://wildchlamydia.github.io/lagenda/)
- LAGENDA download test (27.11.2026): requesting the annotation file from Google Drive returned "Google Drive - Quota exceeded"; the size of the image archive could not be read. — [LAGENDA page (Drive links)](https://wildchlamydia.github.io/lagenda/)
- The MiVOLO repository is listed as Apache-2.0 but points to a separate `license` file; the license of the model checkpoints is not stated on the README. — [MiVOLO GitHub](https://github.com/WildChlamydia/MiVOLO)
- **UTKFace** (for comparison): "available for non-commercial research purposes only". — [UTKFace page](https://susanqq.github.io/UTKFace/)
- A web search found Hugging Face copies only for AgeDB, and none for IMDB-Clean, APPA-REAL or LAGENDA. The search was not exhaustive. — [HF AgeDB copy](https://huggingface.co/datasets/Mohammadjamalmaamo/agedb)

### Inferences
- The unofficial AgeDB Hugging Face copy should not be used. AgeDB's terms forbid further distribution, so the upload most likely violates them, and the project's dataset provenance must be explainable in the exam and paper. The official route (email for the password) is the legitimate one. Approval time is unknown and depends on one person replying, so the team should request it early if AgeDB is chosen.
- LAGENDA has the most permissive license (CC BY 2.0, commercial use not excluded). In practice, Google Drive quota limits may delay the download; a retry later or copying into one's own Drive usually helps (common Drive behaviour, not verified here).
- All datasets are web-scraped photos of real people. For a German university project, the paper should state that the data are used only for non-commercial research, under the respective terms, and stored only locally. This matches the team's rule that data never goes to GitHub.

### Gaps
- Whether lap.chalearn.eu still serves APPA-REAL, and under which license, was not verified; only the deprecated page was fetched.
- Whether AgeDB's Dropbox link still works and whether the contact email is still answered (the first author may have left Imperial) was not verified.
- No GDPR-related withdrawal or restriction notice was found for any of these datasets, but no formal statement on GDPR compliance was found either.
- KANFace access conditions were not checked.

## 4. Image style, resolution, existing crops and how easy a re-crop to "MediaPipe box + 5 %" is

### Takeaway
All candidates are in-the-wild web photos. IMDB-Clean, APPA-REAL, AgeDB (with the official preprocessing) and IMDB-WIKI crops all use a 40 % margin, much looser than the team's 5 % crop. Re-running MediaPipe on the provided crops (or, for IMDB-Clean and LAGENDA, using the provided face boxes) is straightforward. LAGENDA consists of full scenes with several people per image, so faces can be small.

### Cited Findings
- IMDB-Clean: `create_imdb_clean_1024.py` crops each face from the full IMDB image with a margin of 0.4 on every side (adapted from IMDB-WIKI's `extractSubImage.m`) and limits the image side to 1024 px (`MAX_SIDE = 1024`). — [create_imdb_clean_1024.py](https://github.com/yiminglin-ai/imdb-clean/blob/master/create_imdb_clean_1024.py)
- The IMDB-Clean CSV columns are filename, age, gender, x_min, y_min, x_max, y_max, head_roll, head_yaw, head_pitch (checked in imdb_train_new.csv). There are also `_1024` CSV versions for the crops, and a RetinaFace prediction CSV with fewer rows than images "because some faces are not detected". — [imdb-clean csvs](https://github.com/yiminglin-ai/imdb-clean/tree/master/csvs); [imdb-clean README](https://github.com/yiminglin-ai/imdb-clean)
- The script writes the cropped images to the folder `imdb-clean-1024`. — [imdb-clean README](https://github.com/yiminglin-ai/imdb-clean)
- IMDB-WIKI face-only version: "40% margin of the face's width and height on all four sides". — [IMDB-WIKI page](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/)
- MiVOLO calls IMDB-clean "highly suitable ... represent a wild domain" but "only includes images of celebrities, which introduces a bias". — [MiVOLO paper](https://arxiv.org/abs/2307.04616)
- APPA-REAL ships the original image plus `X.jpg_face.jpg`, "the cropped & rotated face with a 40% margin", found with the Mathias et al. detector at several rotations, and a `.mat` file with detection metadata. — [ChaLearn APPA-REAL page](https://chalearnlap.cvc.uab.es/dataset/26/description/)
- APPA-REAL extended annotations include "old photo vs modern photo". — [Clapes et al. 2018](https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w48/Clapes_From_Apparent_to_CVPR_2018_paper.pdf)
- AgeDB: in-the-wild, "different poses, containing noise, bearing various expressions, containing occlusions". For DEX experiments the authors ran the Mathias detector with an extra 40 % margin and discarded images without a proper detection. — [AgeDB paper](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w33/papers/Moschoglou_AgeDB_The_First_CVPR_2017_paper.pdf)
- MiVOLO: "each image in the [AgeDB] dataset is a face crop, we take center crop". — [MiVOLO paper](https://arxiv.org/abs/2307.04616)
- AgeDB includes historical photos, as the Albert Einstein Wikipedia example in the paper shows. — [AgeDB paper, Fig. 1](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w33/papers/Moschoglou_AgeDB_The_First_CVPR_2017_paper.pdf)
- CACD: faces "detected and croped by openCV face detector"; 16 landmarks (Intraface) are provided. — [CACD page](https://bcsiriuschen.github.io/CARC/)
- LAGENDA: full Open Images photos, "minimal celebrity data". The CSV has img_name, age, gender, face box (x0, y0, x1, y1) and person box; -1 marks missing values. All detectable faces and persons are given. — [LAGENDA page](https://wildchlamydia.github.io/lagenda/)
- Resolution matters a lot: ResNet-50 (IMDB-pretrained) MAE on UTKFace is 5.83 / 4.81 / 4.38 at 64 / 128 / 256 px input, and on AgeDB 8.43 / 6.90 / 5.81. — [Paplham & Franc, arXiv 2307.04570v3](https://arxiv.org/html/2307.04570v3)
- Facial coverage matters less: UTKFace MAE 4.63 (eyes and mouth) / 4.44 (chin and forehead) / 4.38 (head); AgeDB 6.06 / 5.84 / 5.81. Alignment differences are "not substantial", e.g. UTKFace 4.49 crop vs. 4.42 rotation vs. 4.44 full alignment. — [Paplham & Franc](https://arxiv.org/html/2307.04570v3)

### Inferences
- The simplest consistent pipeline for every added dataset is to run the same MediaPipe detector as in the demo on the provided 40 %-margin crops (IMDB-Clean 1024 crops, APPA-REAL `_face.jpg`, AgeDB images, CACD crops), add 5 %, and resize to 224. The 40 % margin leaves enough room for MediaPipe to find the whole face. This keeps the crop statistics identical to UTKFace training and the webcam demo. That matters because the team saw large MAE differences between 5 % and 20 % margins.
- For LAGENDA, the provided face boxes (or MediaPipe on a region around them) give the crop, but faces that are small in the scene should be filtered out (for example, a minimum face side of about 100 px). The resolution results above show low-resolution faces hurt.
- AgeDB images are already face crops of unknown tightness. If MediaPipe fails on very tight crops, padding the image before detection may be needed. Some AgeDB photos are old black-and-white images, which differ from webcam conditions.

### Gaps
- No resolution statistics were found for AgeDB, APPA-REAL, CACD or LAGENDA faces.
- Whether MediaPipe detects faces reliably on all provided crops was not tested.

## 5. Diversity: ethnicity and gender balance

### Takeaway
Only LAGENDA reports a near 50/50 gender balance by design (41,457 male, 42,735 female persons). IMDB-Clean is 55 % male (computed). No dataset in scope publishes ethnicity percentages on its project page. IMDB-Clean, AgeDB and CACD are celebrity datasets, and APPA-REAL is reported to over-represent Caucasians.

### Cited Findings
- LAGENDA: 41,457 male and 42,735 female persons, with gender balanced within each 5-year age group; ethnicity is not reported. — [MiVOLO paper](https://arxiv.org/abs/2307.04616); [LAGENDA page](https://wildchlamydia.github.io/lagenda/)
- IMDB-Clean, computed from the CSVs: 158,553 male vs. 127,393 female images (55.4 % male); test split 33,474 M / 22,613 F. — [imdb-clean csvs](https://github.com/yiminglin-ai/imdb-clean/tree/master/csvs)
- IMDB-clean has a celebrity bias. — [MiVOLO paper](https://arxiv.org/abs/2307.04616)
- AgeDB subjects are "actors/actresses, writers, scientists, politicians"; gender labels exist, but no counts were given in the text read. — [AgeDB paper](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w33/papers/Moschoglou_AgeDB_The_First_CVPR_2017_paper.pdf)
- APPA-REAL extended annotations add gender, ethnicity (Caucasian, Asian, African/Afro-American), makeup, photo age and expression. Asian subjects show a "more pronounced and constant underestimation of apparent age". — [Clapes et al. 2018](https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w48/Clapes_From_Apparent_to_CVPR_2018_paper.pdf)
- A search snippet states that in APPA-REAL "the Caucasian group is highly over-represented"; the exact source page was not verified (it appeared together with [Clapes et al. 2018](https://openaccess.thecvf.com/content_cvpr_2018_workshops/w48/html/Clapes_From_Apparent_to_CVPR_2018_paper.html)).
- MORPH (not a candidate): about 80 % African American; AFAD: mainly Asian. — [Paplham & Franc](https://arxiv.org/html/2307.04570v3)

### Inferences
- IMDB-Clean, AgeDB and CACD are mostly Western celebrities, so they probably add mainly White faces. Adding them could raise the share of older White faces, which helps the group with the largest UTKFace error in the team's evaluation (White 5.26 on val). It does little for the other groups. Celebrities' older faces may also look younger than average (make-up, cosmetic procedures, professional lighting), which might keep some 60+ underestimation in place. This is plausible but not quantified in any source found.
- LAGENDA (Open Images/Flickr, "minimal celebrity data") is probably closer to ordinary people, as at the KI-CON. However, it publishes no ethnicity statistics.

### Gaps
- No ethnicity percentages were found for IMDB-Clean, AgeDB, CACD or LAGENDA. A tool such as a FairFace classifier could estimate them, but that was not done.

## 6. Download size and practical preparation effort

### Takeaway
IMDB-Clean is by far the heaviest: its official script downloads all ten full IMDB archives (about 269 GB) before cropping. AgeDB (about 183 MB judging by the HF copy), APPA-REAL, CACD (3.5 GB of faces) and LAGENDA are manageable. Effort for each is mainly re-cropping with MediaPipe and writing a small loader that maps labels to the UTKFace format.

### Cited Findings
- IMDB-Clean `run_all.sh` runs `wget` for `imdb_0.tar` to `imdb_9.tar` from the ETH server, extracts them, then runs `create_imdb_clean_1024.py` for test, valid and train; the script prints "This can take about 1 hr". — [run_all.sh](https://github.com/yiminglin-ai/imdb-clean/blob/master/run_all.sh)
- The IMDB full-image parts are 27, 26, 28, 29, 26, 29, 27, 27, 26 and 24 GB, about 269 GB in total. The IMDB faces-only crop file is 7 GB, the WIKI full set 3 GB and WIKI faces only 1 GB. 7-Zip is recommended because some tools corrupt the .tar files. — [IMDB-WIKI page](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/)
- The IMDB-Clean CSVs are small: about 33 MB (train), 8 MB (valid) and 10 MB (test), downloaded on 27.11.2026. — [imdb-clean csvs](https://github.com/yiminglin-ai/imdb-clean/tree/master/csvs)
- The IMDB-Clean filenames follow IMDB-WIKI naming, e.g. `88/nm0810488_rm2655369984_1947-5-16_2010.jpg` (birth date and photo year in the name). — [imdb-clean csvs](https://github.com/yiminglin-ai/imdb-clean/tree/master/csvs)
- CACD: original face images 3.5 GB, metadata 817 KB, metadata plus features 4.4 GB. — [CACD page](https://bcsiriuschen.github.io/CARC/)
- AgeDB HF copy: 183 MB for 16,488 images (gives a sense of the size; not the official file). — [HF dataset page](https://huggingface.co/datasets/Mohammadjamalmaamo/agedb)
- APPA-REAL: one zip with train/valid/test folders and CSVs gt_avg_*.csv; size not stated. — [ChaLearn APPA-REAL page](https://chalearnlap.cvc.uab.es/dataset/26/description/)
- LAGENDA: images and annotation CSV as separate Google Drive files; the Drive quota was exceeded on 27.11.2026. — [LAGENDA page](https://wildchlamydia.github.io/lagenda/)

### Inferences
- About 269 GB is too much for a laptop in OneDrive. On the HSD server it is feasible only if there is enough disk space and the transfer from ETH is allowed. The cropped IMDB-Clean output (max 1024 px) will be much smaller than the raw tars, which can be deleted after cropping, as the script already does with `rm -rf imdb_$i.tar`.
- A lighter, unofficial shortcut would be the 7 GB `imdb_crop.tar` (40 % margin crops from the original weak detector), keeping only files listed in the IMDB-Clean CSVs. However, the original crop may show a different face than the cleaned IMDB-Clean box, which reintroduces label noise. It would need an extra check (for example, IoU between the original `face_location` and the IMDB-Clean box). This is an untested idea.
- Since the goal is 40+/60+, a sensible plan is to add only a selected subset of IMDB-Clean: for example all 60+ train images (about 11k) plus a sample of 40-59. That fixes the imbalance without letting 30-39-year-old celebrities dominate. This also reduces training time per epoch on the shared GPU.
- AgeDB and APPA-REAL can be prepared in hours rather than days: small download, re-crop with MediaPipe, parse age from file name or CSV.

### Gaps
- Exact file sizes of the APPA-REAL zip, the official AgeDB zip and the LAGENDA image archive could not be determined.
- Which IMDB folders each `imdb_i.tar` contains (that is, whether a partial download is possible) was not checked.

## 7. Overlap / duplicates with UTKFace and test-leakage risk

### Takeaway
No published audit of image overlap between UTKFace and these datasets was found. UTKFace says only that its images were "collected from the Internet", and the FairFace paper's dataset table reportedly lists MORPH, CACD and the web as UTKFace sources (from a search snippet). Adding CACD (or MORPH) therefore carries a real risk of exact duplicates of UTKFace val/test images. For web-celebrity sets (IMDB-Clean, AgeDB) near-duplicates are plausible but unquantified. LAGENDA (Open Images) is the least likely to overlap.

### Cited Findings
- UTKFace: "all the images are collected from the Internet which are not property of AICIP"; 20k+ images, 0-116 years. — [UTKFace page](https://susanqq.github.io/UTKFace/)
- A search summary of the FairFace paper states that its dataset table lists UTKFace's sources as "MORPH, CACD, Web". Only a snippet was seen; the table was not read in full. — [FairFace paper, arXiv 1908.04913](https://arxiv.org/pdf/1908.04913.pdf)
- UTKFace has no identity annotations, so subject-exclusive splits (or identity-based deduplication) cannot be enforced. — [Petrucci et al. 2026](https://arxiv.org/html/2605.29230)
- Identity leakage inside multi-image datasets (MORPH, AgeDB, AFAD) inflates results under random splits; Paplham & Franc use subject-exclusive splits. — [Paplham & Franc](https://arxiv.org/html/2307.04570v3)
- MiVOLO matched UTKFace crops back to full-size originals; all but 4 faces matched, which shows UTKFace's original web images are traceable. — [MiVOLO paper](https://arxiv.org/abs/2307.04616)
- IMDB-Clean itself: computed from the CSVs, train and valid share 5,303 IMDB person IDs, while test shares none with train or valid. The paper calls all three splits "subject-independent", which conflicts with the CSV contents. — [imdb-clean csvs](https://github.com/yiminglin-ai/imdb-clean/tree/master/csvs) vs. [FP-Age](https://arxiv.org/abs/2106.11145)

### Inferences
- Before training, the added images should be checked against UTKFace val and test, and any near-duplicates removed. Two simple options are a perceptual hash (pHash) of the face crop or a cosine-similarity check of face embeddings with a high threshold, comparing added images against val+test only. This is cheap and can be explained in the paper ("we removed X near-duplicates").
- CACD should be avoided for this reason, as well as for its age range and noise.
- If the team still wants an independent external test set later (their plan mentions "zweiter Datensatz nur als Test"), the dataset used for that test must not also be added to training. AgeDB and APPA-REAL are the usual external test sets, so using IMDB-Clean or LAGENDA for training keeps AgeDB/APPA-REAL free for cross-dataset testing.
- For the IMDB-Clean split overlap: it does not matter here, because all IMDB-Clean splits would be used as training data only.

### Gaps
- No quantitative duplicate count between UTKFace and IMDB-WIKI/IMDB-Clean, AgeDB, APPA-REAL, CACD or LAGENDA was found.
- The FairFace table claim about UTKFace sources (MORPH, CACD) was not verified from the full paper.

## 8. Typical MAE and cross-dataset / combined-training results

### Takeaway
The most directly relevant evidence comes from Paplham & Franc (CVPR 2024). With a ResNet-50 like the team's, IMDB-WIKI pretraining (cleaned labels) lowers UTKFace MAE from 4.75 (ImageNet init) to 4.38, and AgeDB from 7.20 to 5.81. IMDB-Clean-trained models generalise far better than raw-IMDB-WIKI or CACD-trained ones (KANFace MAE about 7.9 vs. about 11.7). LAGENDA-trained and IMDB-Clean-trained MiVOLO models reach almost the same MAE on AgeDB (5.55 vs. 5.58). No study of directly mixing UTKFace with these datasets in one training set was found.

### Cited Findings
**Pretraining / combined data (most relevant)**
- Paplham & Franc pretrain ResNet-50 from ImageNet weights on IMDB-WIKI (EM-CNN-cleaned labels, cross-entropy, 100 epochs, lr 1e-3), then train on each dataset. Resulting MAE (IMDB init / ImageNet init / random init): UTKFace 4.38 / 4.75 / 5.32; AgeDB 5.81 / 7.20 / 7.65; MORPH 2.81 / 2.96 / 3.01. — [Paplham & Franc, arXiv 2307.04570v3](https://arxiv.org/html/2307.04570v3)
- FP-Age: pretraining on IMDB-Clean then fine-tuning on MORPH gives MAE 1.90, vs. 2.04 when trained directly on MORPH. — [FP-Age](https://arxiv.org/abs/2106.11145)
- FP-Age Table VII, tested on KANFace: DEX trained on IMDB-Clean 7.91 vs. IMDB-WIKI raw 11.70 vs. CACD 11.90 (DLDL: 9.84 / 12.19 / 11.66; DLDL-V2: 8.05 / 11.46 / 10.88). — [FP-Age](https://arxiv.org/abs/2106.11145)

**Cross-dataset results**
- Trained on IMDB-Clean, tested without fine-tuning (FP-Age Table XI): DEX gives FG-Net 6.52, MORPH 5.63, KANFace 7.91, CACD-test 6.08; FP-Age (best) gives 5.60 / 4.67 / 6.81 / 5.60. — [FP-Age](https://arxiv.org/abs/2106.11145)
- Paplham & Franc: "The best cross-dataset results are achieved by training on either UTKFace or CLAP2016. The worst ... when models are trained on AFAD or MORPH." Examples: UTKFace-trained tested on AgeDB 6.61; AgeDB-trained tested on UTKFace 8.45; MORPH to AgeDB 9.66; AFAD to AgeDB 15.70. — [Paplham & Franc](https://arxiv.org/html/2307.04570v3)
- MiVOLO-D1 tested on AgeDB (face only): trained on LAGENDA 5.55 MAE / 55.08 % CS@5; trained on IMDB-cleaned 5.58 / 55.54 %. — [MiVOLO GitHub](https://github.com/WildChlamydia/MiVOLO)
- The original DEX (trained on IMDB-WIKI, no fine-tuning) gets MAE 13.1 on AgeDB. — [AgeDB paper](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w33/papers/Moschoglou_AgeDB_The_First_CVPR_2017_paper.pdf)

**Typical within-dataset MAE**
- Unified benchmark, ResNet-50, IMDB-WIKI-pretrained init, subject-exclusive splits: cross-entropy baseline AgeDB 5.81, AFAD 3.14, CACD2000 3.96, CLAP2016 4.49, MORPH 2.81, UTKFace 4.38. Regression baseline: 6.23, 3.17, 4.06, 4.65, 2.83, 4.72. Best (FaRL backbone): 5.64, 3.12, 3.96, 3.38, 3.04, 3.87. — [Facial-Age-Estimation-Benchmark GitHub](https://github.com/paplhjak/Facial-Age-Estimation-Benchmark)
- IMDB-Clean: FP-Age 4.68 MAE / 63.78 % CS5; VOLO-D1 face only 4.29 / 67.71 %; with gender 4.22 / 68.68 %. — [FP-Age](https://arxiv.org/abs/2106.11145); [MiVOLO GitHub](https://github.com/WildChlamydia/MiVOLO)
- LAGENDA test: MiVOLO-D1 trained on the proprietary LAGENDA trainset 3.99 (face+body); MiVOLO v2 (384 px) 3.65. Aggregated human annotators: 3.47. — [MiVOLO GitHub](https://github.com/WildChlamydia/MiVOLO); [MiVOLO paper](https://arxiv.org/abs/2307.04616)
- APPA-REAL: MiVOLO-Next reports APPA-Real MAE 4.07. — [MiVOLO GitHub](https://github.com/WildChlamydia/MiVOLO)
- MiVOLO's UTKFace protocol uses only ages 21-60 (13,144 train, 3,287 test), so its UTKFace MAE (about 4.2) is not comparable with full-range UTKFace numbers. — [MiVOLO paper](https://arxiv.org/abs/2307.04616)
- In the 2026 zero-shot benchmark (adults seen, 60+ and children unseen), unseen-age MAE is 12.07 ± 0.46 vs. 4.84 ± 0.12 for seen ages. That shows how strongly models fail on age ranges missing from training. — [Petrucci et al.](https://arxiv.org/html/2605.29230)

### Inferences
- The team's setup (ImageNet ResNet-50, about 4.6-4.7 MAE on UTKFace val) is close to Paplham & Franc's ImageNet-init number (4.75 on their split). Their IMDB-WIKI-init result (4.38) suggests a realistic overall improvement of a few tenths of a year from extra IMDB data. The improvement for 40+/60+ is probably larger, because that is where UTKFace lacks data, but no per-age-group numbers were found. Splits and losses differ, so this is an analogy, not a prediction.
- Two simple ways to use the extra data, both explainable: (a) mix the extra images into the UTKFace training set, possibly only 40+ images to fix the age imbalance; (b) pretrain on the extra data, then fine-tune on UTKFace train, as Paplham & Franc did. Option (b) keeps UTKFace's label convention dominant at the end, which may matter given the DEX-estimated UTKFace labels (section 2).
- Overall ranking for the team's goal (reduce 40+/60+ error, training only, two students, limited time):
  1. **IMDB-Clean, subset 40+/60+**: most older real-age faces, proven to transfer, MIT annotations. Downsides: about 269 GB raw download, celebrity bias, academic-only images.
  2. **AgeDB**: cleanest real-age labels up to 101, small and quick. Downsides: email-gated access, no redistribution, and it removes the most common external test set.
  3. **LAGENDA**: well balanced up to about 65, permissive CC BY 2.0, ordinary people. Downsides: crowd-estimated (apparent) labels, scene images with small faces, Drive quota problems.
  4. **APPA-REAL**: real age plus apparent age, free download. Downside: only 4,113 train images, probably mostly 20-40, so little 60+ gain; better as an external test set.
  5. **CACD**: not recommended (max age 62, rough labels, authors advise against age estimation, possible UTKFace source overlap).

### Gaps
- No published experiment combining UTKFace with IMDB-Clean, AgeDB, APPA-REAL or LAGENDA in one training set, with per-age-group (40+/60+) MAE, was found.
- MiVOLO's Table 2/3 cross-dataset numbers (for example, IMDB-clean-trained tested on UTKFace and LAGENDA) could not be reliably extracted from the PDF text (garbled two-column layout) and are therefore not quoted.
- No per-age-group MAE for models trained with extra data and tested on UTKFace was found.
