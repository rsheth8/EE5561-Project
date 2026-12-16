# C1/C2 audit evidence (prepared by the coding assistant for Rahil's review)

Produced by `scripts/dec15_c12_audit.py`; see its docstring for definitions. This folder holds evidence only. The audit finding (confirmed bug / correct implementation of a weak method / unresolved) is for Rahil to state after checking these numbers and the code in `hdr/classical.py`.

- `A_synthetic.csv`: forward-model round trip and controlled disagreement / invalid-warp cases.
- `B_pixel_trace.json`: step-by-step trace of single pixels (green channel) on a validation scene, checked against `merge()`.
- `C_regions_val.csv`, `C_regions_pooled.csv`: where C0/C1/C2 error comes from on the 5 validation scenes.
- Also relevant: `results/dec15/test/cross_check_vs_nov.csv` shows C0-C2 test scores reproduce November's exactly (max 7e-15 dB) in a different runtime.
