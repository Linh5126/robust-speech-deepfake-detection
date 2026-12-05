# Package verification

- Research source: FP32 AASIST and Robust V2 code from the archived project; baseline/V1 source files matched the corresponding V2 source files.
- Checkpoints: five best checkpoints recovered from report.zip; all four primary SHA-256 hashes match the historical demo/benchmark fingerprints. The optional repeat-seed hash is recorded from its Note 15 checkpoint.
- Results: original measured metrics and training config/history are preserved, with local model-path fields removed from metrics and Kaggle mount paths normalized in provenance metadata. The score archive omits obsolete absolute audio paths. No raw audio, API credentials, or optimizer-resume `last.pt` files are shipped in the repository.
- Verification: 11 research tests passed; 21 demo tests passed with all five supplied checkpoints. Demo startup check found all five checkpoints and FFmpeg. Tests use small CPU fixtures; this is not a rerun of the complete training/evaluation.
- Notebook maintenance: clean cell outputs; path discovery fixes for 01/03/04/16; preserve self-contained source and experiment settings. No GPU notebook runs were repeated after path-only edits.
- Full submission report and model/score artifacts remain separate from the Git-ready source archive to allow privacy and licensing review.
