# Papers brief: multi-view 3D counting and its building blocks

Generated 2026-12-12 by `scripts/scout_intel.py papers` from the arXiv and Semantic Scholar APIs (2024-2026). Trick and metric columns are keyword extractions from the abstract, not summaries; repo is the first code link found in the abstract.

## Multi-view 3D object counting

| year | title | trick | metric (abstract) | cites | repo |
|---|---|---|---|---|---|
| 2026 | [Automated Counting of Stacked Objects in Industrial Inspection](https://arxiv.org/abs/2603.15470v1) | synthetic data | - | - | - |
| 2026 | [Learning Spherical Occupancy Profiles for Multi-View 3D Reconstruction and Generation](https://arxiv.org/abs/2608.23206v5) | - | F1 scores of 4.15% | - | - |
| 2026 | [TriViewBench: Controlled Complexity Scaling for Multi-View Structural Reasoning in MLLMs](https://arxiv.org/abs/2606.26029v1) | synthetic data | - | - | - |
| 2026 | [Counting What Matters: Reducing Redundant Object Detections in Overlapping UAV Mapping Ima](https://arxiv.org/abs/2611.21076v1) | - | mAP50 | - | https://github.com/RoblabWh/argus |
| 2026 | [SVCBench: A Streaming Video Counting Benchmark for Spatial-Temporal State Maintenance](https://arxiv.org/abs/2603.12703v3) | - | - | - | - |
| 2026 | [Getting to the Point: Pointing Improves LVLMs at Counting](https://arxiv.org/abs/2603.21746v2) | synthetic data | - | - | - |
| 2025 | [Seeing from Another Perspective: Evaluating Multi-View Understanding in MLLMs](https://arxiv.org/abs/2504.15280v2) | - | - | - | - |
| 2025 | [Generalized-Scale Object Counting with Gradual Query Aggregation](https://arxiv.org/abs/2511.08048v1) | exemplar prompts | accuracy by 10% | - | - |
| 2025 | [CountGD++: Generalized Prompting for Open-World Counting](https://arxiv.org/abs/2512.23351v2) | exemplar prompts, text prompts, synthetic data | - | - | https://github.com/niki-amini-naieni/CountGDPlusPlus |
| 2025 | [Your Vision-Language Model Can't Even Count to 20: Exposing the Failures of VLMs in Compos](https://arxiv.org/abs/2510.04401v1) | - | - | - | - |
| 2025 | [CountingFruit: Language-Guided 3D Fruit Counting with Semantic Gaussian Splatting](https://arxiv.org/abs/2506.01109v3) | 3D Gaussians | recall on Pfuji-Size_Orch2018 | - | - |
| 2025 | [Field2Sim: Turning In-Field Images into Simulation-Ready Plant Assets](https://arxiv.org/abs/2510.01848v2) | 3D Gaussians | reduces fruit-count error from 20.0% | - | - |

## Feed-forward correspondence (VGGT / MASt3R / DUSt3R)

| year | title | trick | metric (abstract) | cites | repo |
|---|---|---|---|---|---|
| 2026 | [InfiniteVGGT: Visual Geometry Grounded Transformer for Endless Streams](https://arxiv.org/abs/2601.02281) | transformer | - | 72 | https://github.com/AutoLab-SAI-SJTU/InfiniteVGGT |
| 2025 | [OmniVGGT: Omni-Modality Driven Visual Geometry Grounded Transformer](https://arxiv.org/abs/2511.10560) | - | - | 38 | - |
| 2025 | [UniPR-3D: Towards Universal Visual Place Recognition with Visual Geometry Grounded Transfo](https://arxiv.org/abs/2512.21078) | - | - | 14 | https://github.com/dtc111111/UniPR-3D |
| 2026 | [MASt3R-Nav: WayPixel Navigation in Relative 3D Maps](https://arxiv.org/abs/2605.24111) | graph formulation | - | 4 | - |
| 2025 | [VGGT-Mapping: A Mapping System for Robot Navigation based on Visual Geometry Grounded Tran](https://www.semanticscholar.org/paper/dad4ace3da587e0eceb41060ef0a09a5e17688bd) | feed-forward | Mapping, a system that constructs dense 3 | 3 | - |
| 2026 | [VGGT-Geo: Probabilistic Geometric Fusion of Visual Geometry Grounded Transformer Priors fo](https://www.semanticscholar.org/paper/17ada31c2dfdfabb274ffc3af9531de6d5568280) | - | precision 3 | 1 | - |
| 2025 | [Sem-MASt3R: Semantically Guided Feature Matching with MASt3R](https://www.semanticscholar.org/paper/902fbf659c543e19aae154fe4b0bc20eb1af6661) | - | accuracy and robustness compared to MASt3 | 1 | https://github.com/DTenore/semmast3r |
| 2026 | [VGGT-Det: Mining VGGT Internal Priors for Sensor-Geometry-Free Multi-View Indoor 3D Object](https://arxiv.org/abs/2603.00912v1) | transformer | mAP@0.25 | - | - |
| 2026 | [Latent Riemannian Flow Matching for Geometry-Grounded 3D Foundation Models](https://arxiv.org/abs/2607.19120v2) | transformer | - | - | - |
| 2026 | [VGGT-Prime: Compute-Adaptive Mixture-of-Heads for Efficient Visual Geometry Transformers](https://arxiv.org/abs/2609.23733v2) | transformer, feed-forward | improving inference speed by up to $14 | - | - |
| 2026 | [HD-VGGT: High-Resolution Visual Geometry Transformer](https://arxiv.org/abs/2603.27222v2) | transformer, feed-forward | - | - | - |
| 2026 | [Mamba-VGGT: Persistent Long-Sequence Video Geometry Grounded Transformer via External Slid](https://arxiv.org/abs/2605.17478v1) | transformer | - | - | - |

## Robust track triangulation (Huber / IRLS / RANSAC)

| year | title | trick | metric (abstract) | cites | repo |
|---|---|---|---|---|---|
| 2026 | [Advancements in 3D field-crop phenotyping using point clouds: a comparative review of sens](https://www.semanticscholar.org/paper/f4df3f9caf1a87a23725537b46bb07e69ffd98ce) | - | - | 23 | - |
| 2024 | [Robust Depth-Aided Visual-Inertial-Wheel Odometry for Mobile Robots](https://www.semanticscholar.org/paper/4b92ce96b4b6ac801d55b0845faed98e6b412996) | uncertainty | - | 7 | - |
| 2026 | [Marginalized Bundle Adjustment: Multi-View Camera Pose from Monocular Depth Estimates](https://arxiv.org/abs/2602.18906) | RANSAC, bundle adjustment | - | 6 | - |
| 2024 | [Avoiding the Anti-Black Trap: Toward a Robust Interpretation of the Racial Triangulation o](https://www.semanticscholar.org/paper/a683e5503312ee746b472d98ae678871af883e2e) | - | - | 6 | - |
| 2026 | [An Improved Point Cloud Processing Framework for 3D Body Measurement of Beef Cattle](https://www.semanticscholar.org/paper/fa4ab099c9678e0df947462aa753affb1a70afc8) | RANSAC | improved 3 | 4 | - |
| 2025 | [Establishing a robust triangulation framework to explore the relationship between hearing ](https://www.semanticscholar.org/paper/8f385d2be556ec733b06d97a2f4fa4e31e7fba35) | - | - | 1 | - |
| 2025 | [Broad Evidence Triangulation Should Be Established for a Valid and Robust Causal Relation ](https://www.semanticscholar.org/paper/1275c339832b6d8962ccf6240aa54ad6cf0304ee) | - | - | 1 | - |
| 2025 | [Robust Estimation of Bump Height for Wafer-Level Packaging Using Optical Triangulation](https://www.semanticscholar.org/paper/1d27362c57af5ba646f18a8fc90ed6cdabc98bdb) | - | - | 1 | - |
| 2024 | [Sparse matching via point and line feature fusion for robust aerial triangulation of photo](https://www.semanticscholar.org/paper/f8cb3d55d19f77acaaf09e533dafe7decd175f2c) | - | - | 1 | - |
| 2024 | [RSSI-Based Distance Triangulation Using A Low-Cost Transceiver: Towards Robust Localizatio](https://www.semanticscholar.org/paper/903ca6073ecc7e4b0825ced0a99eff92ae150911) | - | - | 1 | - |
| 2026 | [Robust Weighted Triangulation of Causal Effects Under Model Uncertainty](https://arxiv.org/abs/2603.01119v2) | uncertainty | - | - | - |
| 2026 | [CityGS-MVS: Large-Scale 3-D Reconstruction With Multiview Guided Gaussian Splatting](https://www.semanticscholar.org/paper/3062f8691cdba2642a923fc78120fb00f843691a) | 3D Gaussians | - | 0 | - |

## Cycle-consistent multi-view matching

| year | title | trick | metric (abstract) | cites | repo |
|---|---|---|---|---|---|
| 2026 | [DerainSplat: Feed-Forward Clean 3D Gaussian Splatting from Sparse Rainy Views](https://arxiv.org/abs/2608.02191v3) | cycle consistency, feed-forward, NeRF, 3D Gaussians | - | - | - |
| 2026 | [ViewSAM: Learning View-aware Cross-modal Semantics for Weakly Supervised Cross-view Referr](https://arxiv.org/abs/2605.02638v1) | - | - | - | - |
| 2026 | [Parallelizable Multi-View Generalized Labeled Multi-Bernoulli Filter](https://arxiv.org/abs/2612.09617v1) | uncertainty | - | - | - |
| 2026 | [MaRO-GS: Mask-Robust Object-Centric Gaussian Splatting from Inconsistent Multi-view Masks](https://arxiv.org/abs/2610.06472v1) | 3D Gaussians | - | - | - |
| 2026 | [Beyond Appearance: A Multi-cue Framework and Large-scale Benchmark for Pedestrian Associat](https://arxiv.org/abs/2607.23803v1) | - | - | - | - |
| 2025 | [Self-Supervised Partial Cycle-Consistency for Multi-View Matching](https://arxiv.org/abs/2501.06000v1) | cycle consistency, self-supervised | - | - | - |
| 2025 | [Leveraging Cycle-Consistent Anchor Points for Self-Supervised RGB-D Registration](https://arxiv.org/abs/2510.14354v1) | cycle consistency | - | - | - |
| 2025 | [Inverse Rendering for High-Genus Surface Meshes from Multi-View Images](https://arxiv.org/abs/2511.18680v1) | graph formulation | - | - | - |
| 2025 | [FusionTrack: End-to-End Multi-Object Tracking in Arbitrary Multi-View Environment](https://arxiv.org/abs/2505.18727v1) | - | - | - | - |
| 2025 | [C-DOG: Multi-View Multi-instance Feature Association Using Connected δ-Overlap Graphs](https://arxiv.org/abs/2507.14095v2) | graph formulation, synthetic data | - | - | - |
| 2024 | [Multi-graph Graph Matching for Coronary Artery Semantic Labeling](https://arxiv.org/abs/2402.15894v2) | cycle consistency, graph formulation | accuracy of 0.9471 | - | - |

## Open-vocabulary counting and detection

| year | title | trick | metric (abstract) | cites | repo |
|---|---|---|---|---|---|
| 2026 | [Count Anything](https://arxiv.org/abs/2605.30846v2) | text prompts, density map | MAE from 23.38 | - | https://github.com/Mengqi-Lei/count-anything |
| 2026 | [IDTCount: Counting Every Instance in Open Vocabulary Video Counting](https://arxiv.org/abs/2611.35164v1) | text prompts | MAE) by 62.5% | - | https://github.com/Joan947/IDTCount |
| 2026 | [RS-OVC: Open-Vocabulary Counting for Remote-Sensing Data](https://arxiv.org/abs/2604.08704v1) | text prompts | - | - | - |
| 2026 | [Test-Time Training for Robust Text-Guided Open-Vocabulary Object Counting](https://arxiv.org/abs/2606.17601v1) | text prompts | - | - | - |
| 2026 | [RT-Counter: Real-Time Text-Guided Open-Vocabulary Object Counting](https://arxiv.org/abs/2606.17561v1) | transformer, text prompts | MAE of 13.30 | - | https://github.com/Jason-Mar1/RT-Counter |
| 2026 | [Consistent Identity Association for Open-Vocabulary Counting in Videos](https://arxiv.org/abs/2611.35140v1) | text prompts, active view selection | MAE by 60% | - | https://github.com/Joan947/CIA |
| 2026 | [MambaCount: Efficient Text-guided Open-vocabulary Object Counting with Spatial Sparse Stat](https://arxiv.org/abs/2606.17650v1) | transformer, text prompts | MAE of 12.23 | - | - |
| 2026 | [Object Counting Across Modalities: Taxonomies, Benchmarks, Applications, and Open Challeng](https://arxiv.org/abs/2608.23845v1) | text prompts, active view selection | - | - | - |
| 2025 | [Beyond Visible Evidence: Open-World Amodal Counting Under Spatial Occlusion](https://arxiv.org/abs/2511.12702v3) | text prompts | MAE by 26.66% | - | https://github.com/Safaeid48/CountOCC |
| 2025 | [YOLO-Count: Differentiable Object Counting for Text-to-Image Generation](https://arxiv.org/abs/2508.00728v1) | text prompts | - | - | - |
| 2025 | [FruitNeRF++: A Generalized Multi-Fruit Counting Method Utilizing Contrastive Learning and ](https://arxiv.org/abs/2505.19863v1) | NeRF, graph formulation, synthetic data | - | - | - |
| 2025 | [InvNeRF-Seg: Fine-Tuning a Pre-Trained NeRF for 3D Object Segmentation](https://arxiv.org/abs/2504.05751v1) | NeRF, synthetic data | - | - | - |

