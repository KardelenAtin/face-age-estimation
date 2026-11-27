# Other face age datasets as training additions to UTKFace (focus: 40+ and 60+)

Research date: 27.11.2026. All "as of November 2026" statements come from pages fetched or search results seen on this date. Where a page could not be opened (404/403) it is said explicitly. Numbers not found in a source are listed under Gaps, not guessed.

## Q1: Size, identities, age range and share of older people (40+ / 60+)

### Takeaway
Only a few candidates have exact-age labels AND real coverage of older ages: AgeDB (1-101), B3FD (0-100, 375k images), LAGENDA (0-95, balanced up to about 65) and, with limits, MORPH II (16-77, but median 33). FG-NET, AFAD, CLAP/APPA-REAL and MegaAge(-Asian, max 70) are young-skewed or small; no source gives exact 60+ counts for most datasets.

### Cited Findings
- **MORPH II (MORPH Album 2, academic):** 55,134 mugshots taken between 2003 and late 2007, 13,617 unique subjects; cleaned set 54,904 images; age min 16, max 77.2, median 33.1, mean 33.0, SD 10.95, Q1 23.4, Q3 41.4 — [Bingham et al., MORPH-II cleaning paper (arXiv 1811.06446)](https://ar5iv.labs.arxiv.org/html/1811.06446)
- MORPH II per UNCW: "Academic MORPH Database" with 55,134 images of 13,618 subjects (search snippet of UNCW page; the page returned 404 when fetched on 27.11.2026) — [UNCW MORPH academic page (indexed snippet)](https://uncw.edu/research/innovation/technology-portfolio/morph); NIST lists about 55,000 images of more than 13,000 people aged 16 to 77 — [NIST Biometric Database entry](https://tsapps.nist.gov/BDbC/Search/Details/338)
- The commercial MORPH line today: MORPH 5 has over 521,000 images of over 106,000 subjects aged 18-89; MORPH 4 has 402,000 images / 67,600 subjects — [UNCW MORPH technology portfolio](https://www.uncw.edu/research/innovation/commercialization/technology-portfolio/morph)
- **FG-NET:** 1,002 images of 82 subjects, ages newborn to 69 — [TIB dataset record](https://service.tib.eu/ldmservice/dataset/fg-net); [arXiv 1601.01876](https://arxiv.org/pdf/1601.01876). About 61 % of images show subjects under 16 and about 81 % under 25 (figure from a search result summarising FG-NET papers; exact attribution not verified) — [search context: arXiv 1601.01876](https://arxiv.org/pdf/1601.01876)
- **MegaAge:** 41,941 in-the-wild face images — [MegaAge project page](http://mmlab.ie.cuhk.edu.hk/projects/MegaAge/); [Zhang et al. 2017, arXiv 1708.09687](https://arxiv.org/abs/1708.09687)
- **MegaAge-Asian:** 40,000 Asian face images — [MegaAge project page](http://mmlab.ie.cuhk.edu.hk/projects/MegaAge/); ages 0 to 70 as described by papers using it (search-snippet level) — [arXiv 1904.00158](https://arxiv.org/pdf/1904.00158); [arXiv 2009.05283](https://arxiv.org/pdf/2009.05283)
- **AFAD (Asian Face Age Dataset):** 164,432 face images — [Survey "Modeling of Facial Aging and Kinship" (arXiv 1802.04636)](https://arxiv.org/pdf/1802.04636); the CORAL paper uses 165,501 faces in the range 15-40 years — [Cao et al., CORAL (arXiv 1901.07884)](https://arxiv.org/pdf/1901.07884); subjects mostly Asian and under 30 (survey snippet) — [arXiv 1802.04636](https://arxiv.org/pdf/1802.04636)
- **All-Age-Faces (AAF):** 13,322 face images (one per individual), ages 2 to 80; 7,381 female, 5,941 male; no per-age counts published on the page — [AAF GitHub](https://github.com/JingchunCheng/All-Age-Faces-Dataset)
- **FairFace:** 108,501 images; age bins 0-2, 3-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69, "more than 70" — [FairFace paper (arXiv 1908.04913)](https://arxiv.org/abs/1908.04913); [HF dataset card](https://huggingface.co/datasets/HuggingFaceM4/FairFace/blob/main/README.md)
- **Adience:** 26,580 photos of 2,284 subjects; 8 age groups 0-2, 4-6, 8-13, 15-20, 25-32, 38-43, 48-53, 60- — [Adience data page (Hassner)](https://talhassner.github.io/home/projects/Adience/Adience-data.html); [Open University page](https://www.openu.ac.il/home/hassner/Adience/data.html)
- **B3FD:** 375,592 images, 53,759 subjects, age labels 0 to 100; subsets B3FD-IWS (from IMDB-WIKI, 245,204 images / 53,568 subjects) and B3FD-CS (from CACD, 130,388 images / 1,831 subjects); README gives no age histogram — [B3FD GitHub README](https://github.com/kbesenic/B3FD)
- **CLAP2015/2016 (ChaLearn LAP apparent age) / APPA-REAL:** CLAP2015 had 4,691 images; 2016 extended it — [Baró et al., ChaLearn LAP 2015](https://openaccess.uoc.edu/bitstream/10609/125266/1/Baro_IEEE_ChaLearn_Looking.pdf). APPA-REAL: 7,591 images, split 4,113 train / 1,500 valid / 1,978 test — [ChaLearn APPA-REAL page](https://chalearnlap.cvc.uab.cat/dataset/26/description/). CLAP2016 has "fewer than 8000 images" — [Paplhám & Franc, CVPR 2024 (arXiv 2307.04570)](https://arxiv.org/html/2307.04570v3). APPA-REAL is skewed to ages 20-40 with few children and elderly (search snippet from an age-bias paper) — [arXiv 2507.07638](https://arxiv.org/pdf/2507.07638)
- **AgeDB:** 16,488 images of 568 celebrities, ages 1 to 101 (about 29 images per person) — [hyper.ai mirror of PwC entry](https://hyper.ai/en/datasets/21151); [Moschoglou et al., CVPRW 2017](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w33/papers/Moschoglou_AgeDB_The_First_CVPR_2017_paper.pdf). A UCF page lists 12,240 images / 440 subjects (likely an older/other version) — [UCF Complexity AgeDB page](https://complexity.cecs.ucf.edu/agedb)
- **LAGENDA (2023, MiVOLO authors):** 67,159 images with 84,192 annotated persons, ages 0 to 95, from Open Images; "near perfect balance" up to about 65, with age and gender balanced in 5-year steps; no counts above 65 — [LAGENDA page](https://wildchlamydia.github.io/lagenda); [MiVOLO paper (arXiv 2307.04616)](https://arxiv.org/pdf/2307.04616)
- **Lifespan / PAL face database (Minear & Park 2004):** 575 individual faces aged 18 to 93, built with special emphasis on recruiting older adults — [Minear & Park 2004, Behav. Res. Methods](https://link.springer.com/article/10.3758/BF03206543)
- **FaceAge (Bontempi et al., Lancet Digital Health 2025):** trained on 58,851 presumed healthy individuals aged 60 or older, data manually curated for 60+; MAE 4.09 years in that range (search-snippet level; full text returned 403) — [Lancet Digital Health](https://www.thelancet.com/journals/landig/article/PIIS2589-7500(25)00042-1/fulltext); "all datasets used to develop FaceAge are publicly available", replication code on GitHub — [Harvard AIM FaceAge page](https://aim.hms.harvard.edu/faceage)
- An analysis of 92 face datasets found older adults under-represented and only one dataset explicitly including the oldest-old — [Park et al., arXiv 2103.09058](https://arxiv.org/pdf/2103.09058)
- A 2025 Scientific Data repository contains *generated* (synthetic) aging faces at three age stages (younger, middle-aged, older 65+), gender-balanced — [Scientific Data 2025](https://www.nature.com/articles/s41597-025-05909-6)

### Inferences
- MORPH II: with Q3 = 41.4, roughly a quarter of images are above about 41; with max 77 and mean 33, 60+ is very likely only a small share (no source gives the exact count). It helps 40-60 more than 60+.
- For 60+, the strongest real-photo candidates are AgeDB (celebrities up to 101), B3FD (0-100, very large, so even a small 60+ share means many images) and LAGENDA (balanced up to ~65; 65+ unclear).
- FG-NET is too small and too young to matter for 60+. MegaAge(-Asian) stops at 70.
- FaceAge's training set (58,851 people 60+) would be ideal if it were released as a curated list; the page claims the source datasets are public but I could not confirm which ones (see Gaps).

### Gaps
- No exact 40+/60+ counts found for MORPH II, AgeDB, B3FD, LAGENDA above 65, AAF, AFAD, MegaAge, APPA-REAL. These can be counted after download from the label files (cheap).
- AFAD full age range not confirmed (the official site afad-dataset.github.io returned 404; "15-72" could not be verified).
- MegaAge train/test split sizes and MegaAge (non-Asian) age range not confirmed.
- APPA-REAL real-age range not stated on the official page.
- FaceAge source datasets (often said to be IMDB-WIKI/UTKFace-derived) not verified; Lancet full text 403.
- Possible lead not researched: VGG-Face2 Mivia Age Estimation (VMAGE) dataset — [MIVIA page](https://mivia.unisa.it/?p=3587); FACES database (young/middle/old adults, Ebner et al. 2010) — [Ebner et al. 2010 PDF](https://devpsy.uni-jena.de/devpsymedia/1275/ebner-riediger-lindenberger-2010-faces.pdf). Both unverified.

## Q2: Label type (exact real age vs apparent age vs groups)

### Takeaway
FairFace and Adience give only age groups and are unsuitable for exact-age L1 regression. MORPH II, FG-NET, AgeDB, B3FD and AFAD give numeric "real" ages (with varying reliability); LAGENDA and CLAP give crowd-estimated apparent age; MegaAge gives ages inferred from human pairwise comparisons. Note that UTKFace itself is labelled by DEX estimates plus manual check, so it is not pure real age either.

### Cited Findings
- **UTKFace (reference):** labels are "DEX estimates, manually verified" — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)
- **MORPH II:** legal age (from records); 1,779 subjects had inconsistent birthdates (1,524 resolved by majority vote, 185 averaged, 70 uncorrectable covering 230 images) — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3); [MORPH-II cleaning paper](https://ar5iv.labs.arxiv.org/html/1811.06446)
- **FG-NET:** legal age — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)
- **AgeDB:** age = year photo taken minus year of birth; manually collected — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3); [AgeDB page](https://ibug.doc.ic.ac.uk/resources/agedb/)
- **CACD2000** (source of B3FD-CS): year taken minus year of birth, "noisy training annotations", "not intended for age estimation" — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)
- **IMDB-WIKI** (source of B3FD-IWS): labels "known to be noisy" — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3); B3FD removes 53 % of IMDB-WIKI and 20 % of CACD samples by unsupervised biometric filtering — [B3FD README](https://github.com/kbesenic/B3FD)
- **AFAD:** year taken minus year of birth from a social network with minimum age 15, users' ages not verified — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)
- **AAF:** age encoded in file name (`%05dA%02d.jpg`), gender in annotation files — [AAF GitHub](https://github.com/JingchunCheng/All-Age-Faces-Dataset)
- **MegaAge / MegaAge-Asian:** each image gets a posterior age distribution derived from human-in-the-loop comparisons ("who is older") against a reference set with known ages, not a single real age — [Zhang et al. 2017 (arXiv 1708.09687)](https://arxiv.org/abs/1708.09687); [MegaAge project page](http://mmlab.ie.cuhk.edu.hk/projects/MegaAge/)
- **CLAP2015/2016:** apparent age, each image annotated by more than 10 people via the AgeGuess platform — [Baró et al. 2015](https://openaccess.uoc.edu/bitstream/10609/125266/1/Baro_IEEE_ChaLearn_Looking.pdf). **APPA-REAL** provides both real and apparent age per image (about 250,000 votes, ~38 per image, SEM of mean apparent age ~0.3) — [APPA-REAL page](https://chalearnlap.cvc.uab.cat/dataset/26/description/)
- **LAGENDA:** crowd-sourced, 10 votes per task for age and gender, aggregated; annotator aggregate MAE 3.47 on control tasks — [LAGENDA page](https://wildchlamydia.github.io/lagenda); [MiVOLO search summary](https://github.com/WildChlamydia/MiVOLO)
- **FairFace:** 9 age bins only — [HF card](https://huggingface.co/datasets/HuggingFaceM4/FairFace/blob/main/README.md)
- **Adience:** 8 age groups only (with gaps between groups, e.g. 3, 7, 14, 21-24) — [Adience data page](https://talhassner.github.io/home/projects/Adience/Adience-data.html)

### Inferences
- **FairFace and Adience are unsuitable for exact-age L1 regression** (no single-age labels; Adience bins even have gaps). At most usable for a group-level sanity check, not as training data for the current loss.
- LAGENDA/CLAP apparent ages are semantically close to UTKFace labels (which are DEX estimates checked by humans), so mixing is less of a contradiction than it first seems; however, apparent age labels of older people may themselves be biased.
- MegaAge labels are "estimated" ages, effectively apparent-like; usable as regression targets (e.g., posterior mean) but not true real age.

### Gaps
- Whether the released MegaAge files contain integer ages or full posteriors was not verified from the files themselves.
- Whether B3FD ages are computed from birth date and photo date (inherited from IMDB-WIKI/CACD) is implied by origin but not stated in the README.

## Q3: License and access (as of November 2026)

### Takeaway
Immediately downloadable for non-commercial research: LAGENDA (CC BY 2.0, Google Drive), B3FD (academic only, SharePoint), APPA-REAL (zip), AAF (Dropbox/Baidu, no license stated), MegaAge(-Asian) (Dropbox, non-commercial terms), AFAD (GitHub tarball; original site 404), FairFace (CC BY 4.0), Adience (registration, credentials shown immediately). Gated: AgeDB (password by email), MORPH II (email request, verified researchers at accredited institutions get a purchase link; price not published; academic page now 404).

### Cited Findings
- **MORPH II:** request by emailing MORPH@uncw.edu; verified researchers at accredited institutions receive a link to purchase; academic set is "for developmental use only"; companies must license the commercial MORPH Longitudinal Database (indexed snippet; page 404 on 27.11.2026) — [UNCW academic MORPH page (snippet)](https://uncw.edu/research/innovation/technology-portfolio/morph). The current UNCW portfolio page lists only MORPH 5, MORPH 4, MORPH Multimedia and MultiMediaLite and gives no prices or academic terms — [UNCW MORPH portfolio](https://www.uncw.edu/research/innovation/commercialization/technology-portfolio/morph)
- **AgeDB:** Dropbox zip, password requested by email; non-commercial research only; no redistribution; access can be terminated any time — [AgeDB ibug page](https://ibug.doc.ic.ac.uk/resources/agedb/)
- **B3FD:** "made available for academic research purposes only"; image copyright with original IMDB-WIKI and CACD owners; files on SharePoint links — [B3FD README](https://github.com/kbesenic/B3FD)
- **LAGENDA:** CC BY 2.0, "do whatever you want, just remember to cite us"; images and annotations on Google Drive — [LAGENDA page](https://wildchlamydia.github.io/lagenda)
- **MegaAge / MegaAge-Asian:** "available for non-commercial research purposes only", no redistribution, internal copies at one site allowed, access may be terminated; direct Dropbox links on project page — [MegaAge project page](http://mmlab.ie.cuhk.edu.hk/projects/MegaAge/)
- **AFAD:** official site afad-dataset.github.io returned 404 on 27.11.2026; data available as 46 split parts (`AFAD-Full.tar.xzaa`...`xzbt`) plus `restore.sh` in the GitHub repo (redirects to John-niu-07/tarball), split "to bypass the github file size limit"; no license stated — [afad-dataset/tarball](https://github.com/afad-dataset/tarball)
- **AAF:** Baidu and Dropbox links; no license stated, only citation request (Cheng et al. 2019, Tsinghua Science and Technology) — [AAF GitHub](https://github.com/JingchunCheng/All-Age-Faces-Dataset)
- **FairFace:** CC BY 4.0 for images and labels — [FairFace GitHub](https://www.github.com/joojs/fairface); [HF card](https://huggingface.co/datasets/HuggingFaceM4/FairFace/blob/main/README.md)
- **Adience:** submit details on a form, then FTP user name/password are shown immediately — [Adience data page](https://talhassner.github.io/home/projects/Adience/Adience-data.html); research purposes only — [exposing.ai](https://exposing.ai/adience)
- **APPA-REAL:** zip download from ChaLearn site; the page states no license or registration requirement — [APPA-REAL page](https://chalearnlap.cvc.uab.cat/dataset/26/description/)
- **FG-NET:** no current official download page found; legacy page http://www-prima.inrialpes.fr/FGnet/html/benchmarks.html not verified as live; TIB lists DOI 10.57702/3fkmq1rs — [TIB FG-NET record](https://service.tib.eu/ldmservice/dataset/fg-net)
- **UTKFace (for comparison):** non-commercial research only; original aligned/cropped link no longer available, HF mirror used — [UTKFace page](https://susanqq.github.io/UTKFace); [HF py97/UTKFace-Cropped](https://huggingface.co/datasets/py97/UTKFace-Cropped/blob/main/README.md)
- **Lifespan/PAL:** referenced at pal.utdallas.edu/facedb in other papers; availability not confirmed — [Minear & Park 2004](https://link.springer.com/article/10.3758/BF03206543)

### Inferences
- For a student team with a poster deadline on 22.12.2026, MORPH II is the least practical: request must likely go through a professor (accredited researcher), there is a fee (amount unknown), and the academic page has disappeared, so turnaround is unpredictable.
- AgeDB needs one email; turnaround unknown but usually feasible within days (not verified).
- LAGENDA has the most permissive license (CC BY 2.0) of all candidates.
- AFAD and AAF have no explicit license; use as academic research with citation only, and mention this in the paper.

### Gaps
- MORPH II academic price and approval time: not published anywhere I could access (academic page 404 on 27.11.2026). Must be asked at MORPH@uncw.edu.
- AgeDB password response time: not documented.
- Whether Adience and FG-NET downloads still work in November 2026 was not tested (pages only seen in search results).

## Q4: Image style, resolution, cropping and re-cropping

### Takeaway
Most in-the-wild candidates (AgeDB, B3FD, LAGENDA, APPA-REAL, MegaAge) are close to UTKFace style; MORPH II is mugshots (controlled frontal, different domain); AFAD is preprocessed tight crops not showing the whole head. B3FD and APPA-REAL ship with wider margins (50 % / 40 %), so they can be re-cropped with MediaPipe to the demo's 5 % margin.

### Cited Findings
- MORPH II: mugshots, standardized conditions — [MORPH-II cleaning paper](https://ar5iv.labs.arxiv.org/html/1811.06446); [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3); embedded example images in the cleaning paper are 400x480 px — [arXiv 1811.06446 PDF](https://arxiv.org/pdf/1811.06446)
- AgeDB, CLAP2016, UTKFace: in the wild — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3); AgeDB images obtained from the Internet — [AgeDB page](https://ibug.doc.ic.ac.uk/resources/agedb/)
- AFAD: "preprocessed; does not capture the whole head" — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)
- B3FD: pre-aligned, cropped with 50 % context, resized to 256x256 — [B3FD README](https://github.com/kbesenic/B3FD)
- APPA-REAL: full images plus `X.jpg_face.jpg` crops (rotated, 40 % margin) from the Mathias et al. detector, plus `.mat` metadata — [APPA-REAL page](https://chalearnlap.cvc.uab.cat/dataset/26/description/)
- LAGENDA: full Open Images photos with face and person bounding boxes in a CSV (IMDB-clean format); some faces without person box (-1) — [LAGENDA page](https://wildchlamydia.github.io/lagenda)
- AAF: "original images" and "aligned faces" folders plus landmark files; resolution not stated — [AAF GitHub](https://github.com/JingchunCheng/All-Age-Faces-Dataset)
- Adience: `faces.tar.gz` (cropped) and `aligned.tar.gz` (cropped and aligned) — [Open University Adience page](https://www.openu.ac.il/home/hassner/Adience/data.html)
- FairFace HF mirror images are 224x224 — [HF mirror ljnlonoljpiljm/FairFace](https://huggingface.co/datasets/ljnlonoljpiljm/FairFace)
- Paplhám & Franc evaluate at 256x256 and stress that the crop/alignment protocol strongly affects comparability — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)

### Inferences
- Since the team's own test showed larger margins hurt (20 % margin MAE 8.19 vs 5.77), new data must be re-cropped with the same MediaPipe 5 % pipeline. That is feasible for B3FD (50 % context), APPA-REAL (full images), LAGENDA (full images + boxes), AgeDB and AAF original images. AFAD crops are already tighter than the head and may not allow a consistent MediaPipe re-crop (MediaPipe may fail or crop differently).
- MORPH mugshots differ in domain (lighting, pose, background) from webcam images; the "webcam" augmentation may only partly bridge that.

### Gaps
- AgeDB, MegaAge, AFAD and AAF image resolutions not verified.
- MediaPipe detection rate on these datasets is unknown; must be measured locally.

## Q5: Ethnic and gender diversity

### Takeaway
MORPH II is ~76 % Black, ~20 % White, ~84 % male; AFAD, AAF and MegaAge-Asian are (East) Asian; FairFace is race-balanced (but group labels only); LAGENDA is age- and gender-balanced (ethnicity not reported). AgeDB/B3FD are celebrity-based (likely Western-heavy, not quantified).

### Cited Findings
- MORPH II (distinct individuals, pre-cleaning, n=13,658): Black 10,332 (~75.7 %), White 2,704 (~19.8 %), Hispanic 547 (~4.0 %), Asian 55 (~0.4 %), Other 20; Male 11,489 (~84.1 %), Female 2,169 (~15.9 %) (paper text gives slightly different male/female numbers) — [MORPH-II cleaning paper](https://ar5iv.labs.arxiv.org/html/1811.06446); "~80 % African American" — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)
- AAF: mostly Asian; 7,381 female / 5,941 male — [AAF GitHub](https://github.com/JingchunCheng/All-Age-Faces-Dataset)
- MegaAge-Asian: Asian faces only — [MegaAge project page](http://mmlab.ie.cuhk.edu.hk/projects/MegaAge/)
- AFAD: mostly Asian — [arXiv 1802.04636](https://arxiv.org/pdf/1802.04636)
- FairFace: balanced race, gender and age; images mainly from YFCC-100M Flickr plus Twitter and newspapers — [FairFace paper](https://arxiv.org/abs/1908.04913)
- LAGENDA: genders balanced within each 5-year age group; ethnicity not discussed — [LAGENDA page](https://wildchlamydia.github.io/lagenda)
- FG-NET: sources conflict on main ethnicity (one says mostly Caucasian, another mostly African) — [TIB FG-NET record](https://service.tib.eu/ldmservice/dataset/fg-net); [arXiv 1601.01876](https://arxiv.org/pdf/1601.01876) (conflict noted in search results)
- APPA-REAL: extended annotations (ethnicity, gender, makeup, expression) available as separate download — [APPA-REAL page](https://chalearnlap.cvc.uab.cat/dataset/26/description/)

### Inferences
- Adding MORPH II would shift training toward Black adult men; adding AFAD/AAF/MegaAge-Asian shifts toward East Asian faces. Either can change the per-ethnicity MAE the team already reports (Asian 3.43 ... White 5.26 on val with EfficientNet), so per-group results must be re-checked after adding data.
- LAGENDA is the only candidate explicitly balanced across age and gender, which directly targets the team's 40+/60+ problem.

### Gaps
- No ethnicity breakdown found for AgeDB, B3FD, LAGENDA, MegaAge (non-Asian), APPA-REAL (only via extra annotations).

## Q6: Download size and preparation effort

### Takeaway
Known sizes: B3FD images 5.73 GB; Adience 936 MB (faces) / 1.9 GB (aligned). Others not stated. Effort is lowest for datasets with age in a CSV/file name and full images (APPA-REAL, AAF, B3FD, LAGENDA); MORPH needs purchase, AgeDB needs a password.

### Cited Findings
- B3FD: images 5.73 GB, metadata 9.76 MB, filtration lists 2.42 MB, MD5 checksums given; CSVs `B3FD_age.csv`, `B3FD-IWS_age.csv`, `B3FD-CS_age.csv`, gender CSVs for IMDB/WIKI — [B3FD README](https://github.com/kbesenic/B3FD)
- Adience: faces.tar.gz 936 MB, aligned.tar.gz 1.9 GB, five fold files (corrected Nov 2014) — [Open University Adience page](https://www.openu.ac.il/home/hassner/Adience/data.html)
- AFAD: 46 split tar.xz parts to reassemble with `restore.sh` — [afad-dataset/tarball](https://github.com/afad-dataset/tarball)
- LAGENDA: CSV with image name, age, gender, face box, person box; -1 = no ground truth — [LAGENDA page](https://wildchlamydia.github.io/lagenda); MiVOLO repo also offers prepared annotations for imdb-clean, utk, adience, lagenda, fairface — [MiVOLO GitHub](https://github.com/WildChlamydia/MiVOLO)
- APPA-REAL: `gt_avg_*.csv` with mean apparent age, SD and real age per image — [APPA-REAL page](https://chalearnlap.cvc.uab.cat/dataset/26/description/)
- AAF: age in file name, gender in `image sets` files — [AAF GitHub](https://github.com/JingchunCheng/All-Age-Faces-Dataset)

### Inferences
- AFAD total size is at most about 46 x 100 MB ≈ 4.6 GB (GitHub per-file limit is 100 MB); actual size unverified.
- The team's existing parse logic only reads UTKFace file names; each extra dataset needs a small loader (CSV or file-name parser) plus MediaPipe re-cropping, roughly one script per dataset. B3FD at 375k images would need a subset (e.g., only 40+) to keep training time near the current ~2 min/epoch.

### Gaps
- Download sizes for AgeDB, LAGENDA, MegaAge, AAF, APPA-REAL, MORPH II, FairFace not found.

## Q7: Overlap/duplicates with UTKFace and label noise

### Takeaway
UTKFace is reported to draw on MORPH, CACD and the web, so MORPH II and B3FD-CS (from CACD) carry a real risk of overlapping identities or even the same images; B3FD-IWS and AgeDB (celebrities) may overlap with UTKFace's web part. Since UTKFace val/test stay fixed, any overlap with those splits would leak test faces into training and inflate results.

### Cited Findings
- FairFace's comparison table lists UTKFace sources as "MORPH, CACD, Web" (search snippet) — [FairFace paper (arXiv 1908.04913)](https://arxiv.org/abs/1908.04913); the UTKFace page itself only says images were collected from the Internet — [UTKFace page](https://susanqq.github.io/UTKFace)
- MORPH has multiple images per person, so random splits can put the same individual in train and test, inflating results — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)
- MORPH II data inconsistencies: race inconsistent for 33 subjects (132 images), gender for 1, birthdate for 1,779 subjects; 457 subjects have one entry only — [MORPH-II cleaning paper](https://ar5iv.labs.arxiv.org/html/1811.06446)
- IMDB-WIKI noisy (bounding box, identity, age); CACD noisy — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3); B3FD filters 53 % of IMDB-WIKI and 20 % of CACD — [B3FD README](https://github.com/kbesenic/B3FD)
- AFAD ages from unverified social network profiles — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)
- The Paplhám paper does not discuss cross-dataset duplicates — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)

### Inferences
- Before training, the team should deduplicate new data against UTKFace val/test (e.g., perceptual hash of the crops, or face-embedding similarity). At minimum, drop B3FD-CS (CACD) and check MORPH if purchased.
- AgeDB celebrities may appear in IMDB-WIKI (B3FD-IWS), so do not add both without dedup.

### Gaps
- No published measurement of actual image-level overlap between UTKFace and MORPH/CACD/IMDB-WIKI/AgeDB found.

## Q8: Typical MAE and cross-dataset / combined-training results

### Takeaway
In a uniform benchmark (ResNet-50, IMDB-WIKI-pretrained, 256x256), intra-dataset MAE is MORPH 2.81, AFAD 3.14, CACD 3.96, UTKFace 4.38, CLAP2016 4.49, AgeDB 5.81. Cross-dataset transfer to UTKFace is poor from AFAD (12.10) and MORPH (8.97), better from CLAP2016 (5.74): domain gaps are large, so adding MORPH/AFAD may not help UTKFace-like/webcam test data. No source found that adds a dataset to UTKFace training and reports UTKFace 40+/60+ MAE.

### Cited Findings
- Intra-dataset MAE, ResNet-50 cross-entropy with IMDB-WIKI init: AgeDB 5.81, AFAD 3.14, CACD2000 3.96, CLAP2016 4.49, MORPH 2.81, UTKFace 4.38; IMDB-WIKI 4.90 — [Paplhám & Franc 2024 (Table 3/6)](https://arxiv.org/html/2307.04570v3)
- Cross-dataset (train -> test): UTKFace -> AgeDB 6.61, AFAD 5.51, CACD 6.56, CLAP2016 4.82, FG-NET 4.78, MORPH 5.09; CLAP2016 -> UTKFace 5.74; AFAD -> UTKFace 12.10; MORPH -> UTKFace 8.97, MORPH -> AgeDB 9.66 — [Paplhám & Franc 2024 (Table 6)](https://arxiv.org/html/2307.04570v3)
- Paplhám & Franc: UTKFace and CLAP2016 are the best training sources for generalization, AFAD and MORPH the worst; "none of the methods" beats plain cross-entropy with IMDB-WIKI pretraining; amount of pretraining data is influential; they do not train on combined datasets — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)
- B3FD authors claim B3FD outperforms all other evaluated public datasets for age estimation (table as image; author claim) — [B3FD README](https://github.com/kbesenic/B3FD); [Bešenić et al., The Visual Computer 2022 (AMiner)](https://www.aminer.org/pub/61dc08d65244ab9dcb915556/picking-out-the-bad-apples-unsupervised-biometric-data-filtering-for-refined-age)
- LAGENDA human annotator MAE 3.47 — [LAGENDA page](https://wildchlamydia.github.io/lagenda)
- FaceAge reports MAE 4.09 years for 60+ (snippet) — [Lancet Digital Health](https://www.thelancet.com/journals/landig/article/PIIS2589-7500(25)00042-1/fulltext)
- A 2025 study reports reduced accuracy for elderly individuals, attributed to under-representation — [Applied Sciences 2025](https://doi.org/10.3390/app151810212)

### Inferences
- MORPH's low MAE (2.81) reflects an easy, homogeneous mugshot domain, not transferability; training on MORPH and testing on UTKFace gives 8.97, so adding MORPH could even bias the model on UTKFace-like data unless the UTKFace share stays dominant.
- Pretraining or co-training on a large, cleaned in-the-wild set (B3FD/IMDB-Clean) is the setup the benchmark finds strongest; for this team the cheapest variant is adding only the 40+ (or 50+) part of B3FD-IWS or LAGENDA to training and checking val MAE per age group (fair comparison: one change per run).

### Gaps
- No published experiment found that combines UTKFace with any of these datasets and reports UTKFace MAE by age group.
- MiVOLO/LAGENDA cross-dataset numbers on UTKFace not extracted.

## Q9: Overall suitability for adding to UTKFace training (synthesis for the 40+/60+ goal)

### Takeaway
Top candidates: (1) LAGENDA (balanced ages up to ~65, CC BY 2.0, direct download, apparent-age labels like UTKFace's estimated ones); (2) B3FD-IWS (huge, 0-100, academic, direct download, needs dedup and subset); (3) AgeDB (exact ages 1-101, celebrities, email password). Secondary: APPA-REAL (small, easy, real+apparent). Not recommended for this project: MORPH II (cost, gating, mugshot domain, mostly young Black men, poor transfer), AFAD/AAF/MegaAge-Asian (Asian-only and/or young/limited labels), FG-NET (tiny), FairFace and Adience (groups only).

### Cited Findings
- LAGENDA balanced to ~65, CC BY 2.0, crowd labels — [LAGENDA page](https://wildchlamydia.github.io/lagenda)
- B3FD 0-100, 375,592 images, academic only, 5.73 GB — [B3FD README](https://github.com/kbesenic/B3FD)
- AgeDB 1-101, non-commercial, password by email — [AgeDB page](https://ibug.doc.ic.ac.uk/resources/agedb/); [hyper.ai](https://hyper.ai/en/datasets/21151)
- MORPH II median age 33, ~76 % Black, ~84 % male — [MORPH-II cleaning paper](https://ar5iv.labs.arxiv.org/html/1811.06446); MORPH -> UTKFace MAE 8.97 — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)
- AFAD -> UTKFace MAE 12.10 — [Paplhám & Franc 2024](https://arxiv.org/html/2307.04570v3)

### Inferences
- Given CLAUDE.md deadlines (poster 22.12.2026), only datasets downloadable without approval are realistic before the poster; AgeDB is possible if the password arrives quickly; MORPH is unrealistic.
- Fair experiment design: keep UTKFace val/test fixed, add only one dataset (or only its 40+ part) per run, re-crop with the same MediaPipe 5 % pipeline, dedup against UTKFace val/test, and compare val MAE per age group (40-49 ... 80-89) and the share of errors >= 10 years.

### Gaps
- Actual age histograms of LAGENDA (65+), AgeDB and B3FD must be computed after download; no source provides them.
