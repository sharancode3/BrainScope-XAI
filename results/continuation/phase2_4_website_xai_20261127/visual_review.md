# Visual review

## Browser and responsive layout

Real Chrome/Playwright ran against the isolated checkout server. Saved captures:

| View | Screenshot | Review |
|---|---|---|
| Desktop initial (1440×1000) | [desktop_initial.png](desktop_initial.png) | Research-only label, status, validation gallery and upload limits visible; “Eval mode” replaces unsupported deterministic claim. No overflow. |
| Desktop benchmark | [desktop_benchmarks.png](desktop_benchmarks.png) | Three historical figures loaded; labels state internal/previously consulted provenance. |
| Desktop live Grad-CAM | [desktop_gradcam.png](desktop_gradcam.png) | Selected raw model is roughly 754px wide versus 377px for each reference; input and selected overlay form the primary 2× visual area. HE and CLAHE are smaller, separately labeled archived references, each with its own filtered input, map and uncalibrated score. |
| Mobile initial (390×844) | [mobile_initial.png](mobile_initial.png) | Upload panel and gallery readable; sidebar opens from menu; no page-wide horizontal overflow. |
| Mobile live Grad-CAM, selected primary | [mobile_gradcam_selected.png](mobile_gradcam_selected.png) | Selected card input, overlay, opacity and score fit at 390px. |
| Mobile live Grad-CAM, HE reference | [mobile_he_reference.png](mobile_he_reference.png) | Full archived HE reference card, own preprocessing label, input, overlay and uncalibrated score. |
| Mobile live Grad-CAM, CLAHE reference | [mobile_clahe_reference.png](mobile_clahe_reference.png) | Full archived CLAHE reference card, own preprocessing label, input, overlay and uncalibrated score. |

No legibility/overlap defect was reproduced in these states. Below the viewport, the reference cards and attribution caveat remain in normal page flow. Internal table cells use their own horizontal overflow where needed.

## PDF inspection

Fresh two-page selected-only PDF rendered to [page 1](report_page_1.png) and [page 2](report_page_2.png). Title, file metadata, single-model table, chart, input, Grad-CAM row and research disclaimer fit within page bounds. The pages contain no HE/CLAHE map or claim that the report includes reference results. Scores are labelled as uncalibrated softmax. This is the generated **per-run** report, not the untouched historical Phase 1 PDF.

## Caveats

Legacy HE/CLAHE checkpoint-specific run seeds/manifests are absent, although their preprocessing parameter matches the archived loader. HE/CLAHE outputs must remain explicitly provenance-limited archived comparisons. The historical benchmark figures are not new-patient results. Model agreement and colored attribution do not establish correctness or anatomy. The app has an API history endpoint but no visible history pane. See [model provenance](model_view_provenance.md) and [flow outcomes](flow_verification.md).
