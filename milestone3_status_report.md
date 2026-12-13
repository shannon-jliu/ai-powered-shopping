# Milestone 3: Status Report
## AI-Powered Grocery Shopping Assistant

**Course:** CS 4701: Practicum in Artificial Intelligence (Fall 2026, Cornell University)  
**Submission Date:** Friday, October 23, 2026  
**Team Members:**  
- Olina Zheng (oz36)  
- Shannon Liu (sjl356)  
- Paige Yun (phy6)  

---

**Note on Document Formatting:**  
This document contains the verbatim text of our original Milestone 2 project proposal. All updates and additions for Milestone 3 are placed directly after the relevant sections under the heading **"[Milestone 3 Update]"** to make new content easy to distinguish.

---

# Title of Project: AI-Powered Grocery Shopping Assistant

**Team Members:**  
- Olina Zheng (oz36)  
- Shannon Liu (sjl356)  
- Paige Yun (phy6)  

**AI Keywords:** Computer Vision, Natural Language Processing, Multimodal AI, Object Detection, Temporal Video Processing  

**Application Setting:** Egocentric grocery shopping assistance using a wearable first-person camera (GoPro) connected to a portable local compute unit, guided by written natural language recipes.  

---

### A Clear and Concise Description of What You Plan to Do

#### Section 1: Big Picture (1–2 Paragraphs)

Grocery shopping guided by recipes is cognitively demanding: shoppers frequently context-switch between reading ingredient lists on handheld devices, navigating crowded aisles, scanning dense product shelves, handling ingredient substitutions or package sizing, and mentally tracking which items have already been collected into the cart. We propose an AI-Powered Grocery Shopping Assistant that combines wearable first-person video capture with multimodal artificial intelligence to guide shoppers in real time. The system takes an arbitrary written natural language recipe as input, parses and canonicalizes the required ingredients into an actionable checklist, and continuously analyzes the shopper’s visual field of view. When required ingredients are detected on shelves or inspected by the user, the assistant verifies the match, updates the checklist state, and alerts the user to missing or upcoming items.

To ensure engineering feasibility and avoid superficial overpromising ("AI slop"), the project is strictly scoped around ingredient-level recognition and semantic checklist reconciliation rather than attempting fine-grained barcode or micro-text brand reading across hundreds of thousands of retail products. Because wearable cameras like GoPros lack onboard neural network accelerators, real-time edge execution will be accomplished by tethering the camera via a direct physical USB-C link (UVC webcam mode) or direct ad-hoc Wi-Fi to a portable laptop carried in the shopper's backpack or shopping cart. Local GPU/MPS acceleration on the laptop runs the detection pipeline in real time and delivers low-latency auditory notifications through Bluetooth earbuds, completely circumventing unstable grocery store Wi-Fi networks while enabling offline benchmark replay for reproducible grading.

---

#### [Milestone 3 Update: Big Picture and System Architecture]

1. Working Prototype Completed:
We have built and verified a working end-to-end prototype of the system. The codebase is organized into modular Python components: camera capture (`src/camera.py`), recipe NLP parsing (`src/recipe_parser.py`), object detection (`src/detector.py`), state tracking (`src/tracker.py`), HUD interface (`src/ui.py`), and the main event loop (`src/main.py`), with all unit tests passing.

2. Hardware and Camera Streaming Adjustments (GoPro Hero 8):
In the original proposal, we assumed the GoPro Hero 8 supported native USB-C UVC webcam output or the Open GoPro Python SDK. During implementation, we discovered two technical constraints:
- The Open GoPro SDK only works with Hero 9 and newer models.
- The Hero 8 does not expose a standard plug-and-play UVC driver. Instead, live USB streaming requires running the GoPro Webcam desktop utility, which creates a virtual camera accessible via macOS AVFoundation.
- Multi-threading issue: Standard OpenCV background capture threads caused segmentation faults on Apple Silicon due to AVFoundation and Metal GPU buffer conflicts. We resolved this by implementing a synchronous frame reader (`FreshFrameGrabber`) with a single-frame buffer (`CAP_PROP_BUFFERSIZE = 1`), successfully capturing stable 1080p video at 30 FPS.

3. Interaction Workflow: Shelf Spotted vs. Cart Confirmed:
Testing in real store settings showed that simply seeing an item on a shelf does not mean the shopper has put it in their cart. Automatically checking items off caused errors whenever the shopper glanced at a shelf while walking. We updated the system to use a two-stage state machine:
- Shelf Alert (in view): When an item is detected for 3 or more consecutive frames, an alert banner appears on screen and an audio chime plays, letting the user know the item is nearby.
- Cart Confirmed (in cart): The item is only marked as found when the user physically confirms it (by pressing the SPACE bar or the item's number key).
- Error Recovery: Users can toggle or uncheck any item at any time by pressing keys 1 through 9.

---

#### Section 2: Core AI Methodology (2–3 Paragraphs)

The core AI challenge will be combining natural language processing and computer vision to connect a recipe to objects / items observed in the grocery store. First, the system will process the recipe and convert it into a structured list of required ingredients, converting the appropriate portion sizes and allergens provided by the user. This involves identifying ingredients from natural language and potentially handling different ways an ingredient can be described (for example, a recipe might call for "two medium yellow onions" while a grocery store product may simply be labeled "yellow onions.") The system will therefore need to determine whether a visually detected product corresponds to an ingredient in the recipe. To achieve this, we will implement an NLP pipeline that extracts ingredient entities into structured triplets (quantity, unit, name) and maps them to canonical grocery categories using embedding-based semantic similarity (e.g., Sentence-Transformers).

The second major component will be visual recognition from the GoPro's first-person video. Because the wearable GoPro cannot run deep learning models onboard, the camera will stream video directly via USB-C or local Wi-Fi to a portable laptop carried in the shopper's backpack or cart, which executes the models locally in real time. We will investigate computer vision models that can recognize grocery products or ingredient categories from video frames. Rather than requiring the system to identify every exact brand, our initial goal will be to identify ingredient-level categories that are relevant to the recipe. We will also investigate temporal information from video, since a product appearing in several consecutive frames should provide stronger evidence than a single blurry detection. The system will maintain a representation of which ingredients have been found and update the shopping list as the user moves through the store, providing immediate auditory feedback via Bluetooth earbuds.

We also plan to explore how different AI approaches affect the system's performance. For example, we can compare a general-purpose vision-language model (such as OWL-ViT or YOLO-World) with a more specialized object-recognition approach (such as a fine-tuned YOLO detector), and compare recognition using individual video frames against recognition using multiple consecutive frames via temporal voting or tracking. This will allow us to investigate the tradeoffs between accuracy, computational cost, inference latency (frames per second on our mobile laptop GPU), and robustness to real-world conditions such as occlusion, motion blur, different lighting, and visually similar products.

---

#### [Milestone 3 Update: AI Methodology and Discoveries]

1. NLP Parser Integration:
Instead of building custom rule heuristics from scratch, we integrated `ingredient-parser-nlp`, a pre-trained Conditional Random Fields (CRF) model designed specifically for recipe text. It separates quantities, units, and preparation words from ingredient names (for example, "2 cups shredded mozzarella cheese, chilled" extracts to name: "mozzarella cheese", quantity: "2", unit: "cups"). We also added regex fallback heuristics to handle unstructured lines.

2. Adoption of YOLO-World v2:
We tested both OWL-ViT and YOLO-World v2 for open-vocabulary detection. OWL-ViT ran at only 3 to 5 FPS on laptop hardware, which was too slow for real-time video. YOLO-World v2 pre-computes offline text embeddings for the recipe ingredients once during startup and sets them as weights in the detection head. This allows the vision backbone to run at 22.4 FPS on an Apple Silicon M3 GPU using PyTorch Metal Performance Shaders (`mps`).

3. PyTorch MPS Compatibility Fix:
On Apple Silicon MPS with PyTorch 2.3+, YOLO-World crashed during automatic layer fusion (`fuse_conv_bn_weights`). We resolved this by pre-fusing the model layers on CPU first (`model.fuse()`) before assigning classes and transferring weights to MPS.

4. Confidence Calibration and Visual Prompts:
- Threshold tuning: Open-vocabulary zero-shot cosine similarity scores in YOLO-World are lower than standard closed-set detector confidences. A standard 0.25 threshold caused true items (like onions) to be missed. We calibrated the threshold to 0.12, giving reliable detection without excess noise.
- Packaging prompt expansion: Generic ingredient names caused false positives (for example, garlic bulbs were misidentified as noodles, and red onions triggered tomatoes). We added an automated visual alias dictionary (`COMMON_FOOD_ALIASES` in `src/recipe_parser.py`) that expands recipe ingredients into realistic shelf packaging phrases, such as "canned crushed tomatoes", "jar of tomato sauce", "garlic bulb", and "box of spaghetti". This significantly reduced misclassifications.

---

#### Section 3: Evaluation Plan and Metrics (2–3 Paragraphs)

Evaluating an end-to-end multimodal AI system presents unique challenges because errors can compound across stages—an extraction error in the recipe parser will cause the vision model to search for the wrong item, while visual false alarms can corrupt the user's checklist state. To determine whether our system is successful, we decouple our evaluation into three complementary levels: isolated NLP benchmarking, controlled computer vision and temporal video benchmarking, and an end-to-end human-in-the-loop user study. First, we will evaluate the accuracy of ingredient extraction from recipes in isolation against a curated benchmark of 50 diverse online recipes (from Recipe1M and Allrecipes) annotated with ground-truth ingredient names, quantities, and allergen flags. We will measure exact match (EM) and token-level F1 for entity extraction. To address semantic ambiguity—such as whether "Roma tomatoes" or "crushed canned tomatoes" correctly satisfy a recipe calling for "tomatoes"—we will evaluate our embedding-based canonicalization layer against human-annotated similarity judgments, measuring whether cosine similarity thresholds can reliably separate acceptable synonyms (e.g., scallions vs. green onions) from invalid substitutions.

For the computer vision component, evaluating continuous first-person video is notoriously difficult because dense per-frame bounding box annotation across extended shopping sessions is intractable, and single-frame metrics like mAP fail to capture real-time video behavior. We will address this through a two-pronged evaluation strategy. First, we will construct a labeled keyframe test set sampled at 1 FPS from egocentric GoPro footage recorded in real grocery stores and mock shelf environments, annotated with bounding boxes across both standard conditions and stress-test conditions (severe motion blur, partial occlusion, crowded shelves, and varied lighting). On these keyframes, we will compute standard object detection metrics: Precision, Recall, F1 score, and mAP at IoU thresholds of 0.5 and 0.5:0.95. Second, to evaluate video-level temporal performance, we will use time-interval event labeling: annotating the start and end timestamps during which target ingredients remain clearly visible in the shopper's interaction field of view. This enables us to evaluate temporal stability directly: measuring detection latency (how many seconds from entering view until confirmation), the reduction in false-positive "flicker" detections achieved by multi-frame temporal voting compared to a single-frame baseline, and the false positive rate per minute of walking footage. We will use this exact benchmark to conduct controlled ablations comparing closed-vocabulary YOLO detection against open-vocabulary vision-language detection (OWL-ViT), and single-frame against temporal windowing to systematically determine their relative merits.

Finally, we will evaluate the complete shopping assistant based on how successfully it helps a human user complete a shopping list in real-world scenarios. Per the course guidelines, we will recruit participants other than ourselves—specifically 4 to 6 Cornell students (including fellow CS 4701 peers)—to perform controlled grocery-shopping tasks. To calibrate our results against human baseline capabilities, participants will complete standardized shopping tasks under two counterbalanced experimental conditions: (A) manual shopping using a traditional written recipe list, and (B) shopping assisted by our wearable AI assistant. We will measure objective task performance metrics: the percentage of required ingredients successfully found (Task Recall), the number of incorrect items gathered (False Positive Rate), the total time required to complete the shopping task, and the number of times the user needs to manually consult the recipe or phone. To evaluate subjective cognitive burden and trust, participants will complete a standardized NASA-TLX survey measuring mental demand, effort, frustration, and confidence in the system's real-time recommendations. This multi-tiered evaluation ensures that we measure not only raw machine learning accuracy, but also the practical utility and robustness of the interactive AI assistant.

---

#### [Milestone 3 Update: Evaluation Progress and Test Harness]

1. Automated Unit Testing:
We set up automated unit tests using Python's `unittest` framework to verify module behavior:
- `tests/test_recipe_parser.py`: Verifies single-line extraction, vegetable entity parsing, canned goods handling, and multi-line parsing (4 tests, all passing).
- `tests/test_tracker.py`: Verifies temporal voting accumulation, false-positive flicker rejection, missed-frame decay, shelf alert transitions, cart confirmations, and manual unchecking (3 tests, all passing).

2. User Study Protocol Refinements:
For the upcoming 4 to 6 participant study, we refined our measurement metrics:
- Shopping completion time: Time elapsed from start to final item placed in cart.
- Lookaway count: Frequency of participants stopping to look down at their phone or paper list in manual versus AI-assisted shopping.
- Accuracy: Recording any incorrect items added to the cart.
- NASA-TLX survey: Assessing whether the assistant reduces mental demand and frustration during shopping.

---

### Section 4: Project Timeline

#### Original Timeline and Status as of Milestone 3

| Target Date | Phase & Workflow Structure | Original Milestones & Deliverables | Status as of Milestone 3 |
| :--- | :--- | :--- | :--- |
| **Sept 11** | **Milestone 2 Submission** | Submit formal project proposal to Canvas. | **Completed** on time. |
| **Sept 12 – Sept 25** | **Parallel Scaffolding & Initial Data Ingestion** | • Validate GoPro USB-C 1080p frame capture at >= 20 FPS.<br>• Implement recipe parsing module.<br>• Set up PyTorch inference harness for YOLOv8/OWL-ViT.<br>• Record initial egocentric video clips. | **Completed**: Video capture running at 30 FPS via AVFoundation. Recipe NLP parser and YOLO-World v2 running on Apple Silicon M3 GPU (`mps`). |
| **Sept 26 – Oct 05** | **Component Integration & Sequential Pipeline** | • Connect NLP checklist to CV detection prompts.<br>• Implement multi-frame temporal voting filter.<br>• Assemble 50-recipe benchmark & keyframe set. | **Completed**: Prompt compilation, alias expansion, and 3-frame temporal voting integrated into working prototype with passing unit tests. |
| **Oct 06 – Oct 16** | **Initial Testing & System Updates** | • Run component benchmarks.<br>• Refine confidence thresholds and temporal windows based on failure modes.<br>• Prepare live demo setup on mock-shelf testbench. | **Completed**: Resolved MPS layer-fusion crash; tuned confidence threshold to 0.12; added two-stage Shelf Alert and Cart Confirmation state machine; added keyboard unchecking shortcuts (1-9). |
| **Mid October (Oct 23)** | **Milestone 3 Submission** | **Status Report & Working Prototype Demo** submitted to course staff. | **Completed**: Status report compiled; prototype code committed to GitHub repository. |
| **Oct 24 – Nov 05** | **End-to-End System & Audio Interface** | • Refine real-time auditory notifications.<br>• Execute quantitative ablation studies.<br>• Pilot dry-run shopping trials with team members. | **On Track**: Audio chimes integrated; completing automated evaluation scripts for batch video recordings. |
| **Nov 06 – Nov 18** | **Human Evaluation & User Study Execution** | • Recruit 4-6 external Cornell students.<br>• Conduct counterbalanced A/B shopping trials.<br>• Collect completion times, accuracy, and NASA-TLX scores. | **Scheduled**: Trials planned in campus grocery stores (Bear Necessities / Anabel's Grocery) starting early November. |
| **Nov 19 – Dec 04** | **Final Analysis, Writing & Deliverables** | • Perform statistical analysis on study and ablation results.<br>• Draft final report.<br>• Record and edit demo video.<br>• Clean and publish code repository. | **On Track**: Work divided across team members; repository active on GitHub. |

---

#### [Milestone 3 Update: Division of Labor]

- Olina Zheng (oz36):
  - Completed: Camera capture module (`src/camera.py`) with AVFoundation buffer stabilization; OpenCV HUD interface (`src/ui.py`); main execution pipeline (`src/main.py`).
  - Upcoming: Lead participant study sessions and log timing data; record and edit the final video demonstration.

- Shannon Liu (sjl356):
  - Completed: Recipe NLP parsing module (`src/recipe_parser.py`) using `ingredient-parser-nlp`; domain-specific food alias dictionary; recipe unit tests (`tests/test_recipe_parser.py`); audio notification integration.
  - Upcoming: Assemble the 50-recipe evaluation benchmark; conduct post-study participant interviews and NASA-TLX score analysis; draft report introduction, NLP methodology, and discussion.

- Paige Yun (phy6):
  - Completed: YOLO-World detector wrapper (`src/detector.py`) and MPS layer-fusion fix; temporal voting state tracker (`src/tracker.py`) with shelf alert and cart confirmation states; tracker unit tests (`tests/test_tracker.py`).
  - Upcoming: Run quantitative ablation scripts (single-frame vs. multi-frame voting, threshold sweeps); draft computer vision architecture, ablation analysis, and GPU performance section for the final report.

---

### Section 5: Existing Resources

We do not need to reinvent the wheel; our project builds on established open-source models, software frameworks, and retail datasets, focusing our effort on multimodal integration, temporal egocentric video processing, and real-time interactive assistance.

#### Software Resources
* **Computer Vision & Tracking:** Ultralytics YOLOv8 / YOLO-World (`ultralytics`), Hugging Face `transformers` for open-vocabulary detection (OWL-ViT, Grounding DINO), and OpenCV for frame capture, pre-processing, and video rendering.
* **Natural Language Processing:** Hugging Face `transformers`, `sentence-transformers` (`all-MiniLM-L6-v2`) for semantic embedding canonicalization, and SpaCy for tokenization and grammatical dependency parsing.
* **Edge Execution & Audio Output:** ONNX Runtime and PyTorch (with Apple Silicon Metal Performance Shaders / CUDA acceleration) for local model execution; `pyttsx3` / local audio synthesis libraries for real-time auditory feedback through Bluetooth headphones.

#### Data Resources (Already Identified)
* **Retail Product Checkout (RPC) Dataset:** An existing large-scale benchmark containing 200 product categories across 83,000 images with varying shelf clutter, occlusion, and lighting, which we will use for baseline pretraining and initial detector validation.
* **SKU-110k Dataset:** An existing benchmark consisting of 11,762 dense retail shelf images with over 1.7 million labeled bounding boxes, utilized to benchmark detection under severe shelf crowding.
* **Recipe1M+ Dataset:** A corpus of over one million structured recipes and ingredient lists, which we will sample to extract standard cooking ingredient vocabularies and construct our 50-recipe evaluation benchmark.
* **Self-Generated Egocentric Video Dataset:** Because public retail datasets feature static top-down or frontal shelf photos rather than first-person moving video, we will generate our own targeted egocentric video corpus. This will consist of 10–15 first-person shopping sessions (1080p, 30 FPS) recorded on campus (e.g., Bear Necessities) and in local stores, with keyframes annotated for ingredient categories and event timestamps labeled for temporal evaluation.

#### Hardware Resources
* **Video Capture:** GoPro HERO action camera equipped with head/chest mounts for first-person egocentric capture.
* **Mobile Edge Compute:** High-performance laptop equipped with a mobile dedicated GPU (NVIDIA RTX) / Apple Silicon (M-series MPS) carried in a backpack/cart for local, offline real-time inference.
* **Connectivity & Feedback:** High-speed USB-C tether (UVC webcam protocol) and Bluetooth earbuds (AirPods) for audio cue delivery.
* **Offline Training Compute:** Desktop NVIDIA GPU workstation (RTX 3080/4090) and Google Colab Pro / Cornell computing resources for model fine-tuning and batch ablation evaluation.

---

#### [Milestone 3 Update: Updated Software and Hardware Toolchain]

- Added Software Resource: `ingredient-parser-nlp` library, replacing manual SpaCy rules with a pre-trained CRF model tailored for recipe parsing.
- Added Software Resource: Ultralytics YOLO-World v2, replacing OWL-ViT due to its faster inference speed (22.4 FPS on Apple Silicon MPS vs. 4 FPS for OWL-ViT).
- Hardware Configuration: GoPro Hero 8 running through the GoPro Webcam utility over USB-C, captured via macOS AVFoundation at 1080p 30 FPS.
- Local Edge Compute: Apple Silicon M3 GPU (PyTorch Metal Performance Shaders backend) for on-device inference without network dependency.

---

### Section 6: Relation to Other Projects (Academic Integrity)

This project is not related to anything else our team members are working on. The work for this project is entirely disjoint from any prior or concurrent coursework, external research projects, or employment. All data collection, model development, and empirical evaluation will be conducted specifically for CS 4701 this semester.

---

### Section 7: References

1. **Minderer, M., et al. (2022).** *Simple Open-Vocabulary Object Detection with Vision Transformers (OWL-ViT).* European Conference on Computer Vision (ECCV).
2. **Cheng, T., et al. (2024).** *YOLO-World: Real-Time Open-Vocabulary Object Detection.* IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
3. **Wei, P., et al. (2019).** *RPC: A Large-Scale Retail Product Checkout Dataset.* arXiv:1901.07249.
4. **Goldman, E., et al. (2019).** *Precise Detection in Densely Packed Scenes (SKU-110K).* IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
5. **Salvador, A., et al. (2017).** *Learning Cross-modal Embeddings for Cooking Recipes and Food Images (Recipe1M).* IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
6. **Reimers, N., & Gurevych, I. (2019).** *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* Conference on Empirical Methods in Natural Language Processing (EMNLP).
7. **Hart, S. G., & Staveland, L. E. (1988).** *Development of NASA-TLX (Task Load Index): Results of Empirical and Theoretical Research.* Advances in Psychology.

---

#### [Milestone 3 Update: Additional References]

8. **Greene, T. (2023).** *ingredient-parser: A Python library for parsing recipe ingredient text into structured data using Conditional Random Fields (CRF).* GitHub: https://github.com/strangetom/ingredient-parser
9. **Radford, A., et al. (2021).** *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* International Conference on Machine Learning (ICML).
10. **Jocher, G., et al. (2024).** *Ultralytics YOLOv8 & YOLO-World Real-Time Computer Vision Framework.* Docs: https://docs.ultralytics.com/models/yolo-world/
11. **Apple Inc. (2024).** *AVFoundation Framework: Capture, Process, and Stream Media on macOS.* Apple Developer Documentation.
