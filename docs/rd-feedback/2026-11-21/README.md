# YOLOv8 OpenRT/RPP R&D Feedback Package

This internal package was finalized on 2026-11-22 from validation and debugging evidence collected through 2026-11-21.

## Deliverables

- `YOLOv8_OpenRT_RPP_Validation_Analysis.md`
  Detailed validation, compatibility, numerical accuracy, performance, SRAM, NMS, engine-cache and Perfetto analysis.
- `YOLOv8_OpenRT_RPP_Validation_Analysis.pptx`
  Sixteen-slide R&D review deck.
- `JIRA_YOLOv8_OpenRT_Compatibility_Performance.md`
  Jira-ready summary, description, reproduction, root-cause classification, implementation goals and acceptance criteria.
- `build_ppt.py`
  Reproducible generator for the PPTX deliverable.

## Evidence Boundary

- Static ONNX inventory: reproduced locally for 15 detect models with ONNX 1.20.1 and ONNX Tool.
- YOLOv8s benchmark: retained repository logs support the 640×640 and 1280×1024 latency discussion.
- Other model latency values: retained in project README/AI_Log, but their raw per-model logs must be recollected before external publication.
- Kernel distribution: based on the user-provided Perfetto screenshot and reported selection. The raw `.pftrace` is not currently retained and must be recaptured.
- Accuracy: no retained standard-dataset mAP report; the package does not claim accuracy certification.
- Internal SDK root causes are classified as hypotheses unless directly supported by runtime logs or application source.

> **Human review required:** Confirm SDK/firmware versions, peak-compute definition, numerical tolerances, mAP threshold, performance targets and ownership before filing the Jira or sharing the package externally.
