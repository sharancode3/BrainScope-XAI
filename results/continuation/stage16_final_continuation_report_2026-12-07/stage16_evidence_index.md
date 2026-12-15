# STAGE 16 — Verified Evidence Index (Stages 00–16)

**Directory:** `C:\SHARAN PROJECTS\BRAINSCOPE-XAI\results\continuation\stage16_final_continuation_report_2026-12-07`  
**Audit Scope:** Source-linked artifact inventory, git worktree commits, claim traceability, and full SHA-256 verification across Stages 00–16. Zero new training runs, zero test-prediction inspections, and zero split edits were performed.

---

## 1. Core Repository, Worktree & Data Manifest State

| Artifact / Worktree | Branch / Ref | Commit SHA-1 / Role | File SHA-256 (Lowercase) |
|---|---|---|---|
| Main Workspace (`C:\SHARAN PROJECTS\BRAINSCOPE-XAI`) | `main` | `4bcbcb68c11049c3ff9f391bebe000e5a7736709` — original untouched app (`resnet18_baseline.pth`); holds Stages 01–03, 05–07, 09–10, 12–16 continuation records & scripts | Workspace root |
| Stage 04 Worktree (`C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage04`) | `stage04-backend-port` | `4bcbcb68c11049c3ff9f391bebe000e5a7736709` — earlier uncommitted port edits + Stage 04/08 continuation reports | Isolated worktree |
| Stage 11 Worktree (`C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage11`) | `stage11-selected-backend` | `ed6c9cb4ef03430764f41219c6f6386adddfa747` (`9` files changed, `+1153/-755`) — verified backend port (`resnet18_frozen_winner.pth`, PIL parity, `6/6` contract tests passing in `4.076s`) | Isolated worktree |
| Fixed Split Manifest (`Dataset\splits\splits.csv`) | `main` | `6,400` slices (`4,480` train / `960` val / `960` test; classes `0..3`); unaltered across all continuation stages | `d11d3a62e955e4631bffd409285f6ce966059c39ecaf1f1f4bbd6d4ed0b133ab` |
| Selected Frozen Checkpoint (`checkpoints\resnet18_frozen_winner.pth`) | `main` / `stage11` | Byte-for-byte reproduction of Phase 1 `raw_rot5_seed17`, Stage 13 `resnet18_raw_rot5_seed17`, and Stage 15 `ctrl_valloss_seed17` | `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f` |
| Legacy Baseline Checkpoint (`checkpoints\resnet18_baseline.pth`) | `main` (`4bcbcb6`) | Still referenced by untouched `main` app (`906/960`, `94.38%` historical internal test acc) | `e632bc2612ccb041a76271bd04ca8d29f97b8a6a40134ca1179e679392c6043b` |
| Historical Preprocessing Checkpoints (`resnet18_clahe.pth` / `resnet18_he.pth`) | `main` | Prior ablations (`913/960` = `95.10%` CLAHE, `751/960` = `78.23%` HE historical internal test acc); unlinked on `stage11` app | `63173af1bed969c93bdeffec5e312e00220af83eb622e06ad85dd21cdad2fca5` / `849b50ea62be55d5ab805f87adbd56936c7e4f2eed24ac3c635a503a19ed35a0` |

---

## 2. Stage-by-Stage Artifact Ledger (Stages 00–16)

### Stage 00 & Historical Pre-Continuation Baselines
- Data Audit Report (`results\audit\data_audit_report.md`): `361623a475ee55cc9ec58bb8a8316ae2ca51d77e4cc72ad7211f709b36883453` (`12,023` bytes) — documents `543` equal coarse 64-bit dHash similarity flags (`0` exact byte duplicates), `0` EXIF/patient IDs, and historical `baseline`/`clahe`/`he` evaluations.
- Final Accuracy Evaluation Report (`results\evaluation\final_accuracy_evaluation_report.md`): `60716fa9d7d017eeb944bd3cb81bdee425c8ceb0073c1e84c1f503abaf8277ce` (`12,462` bytes) — pre-consulted internal holdout report (`936/960`, `97.50%` single-seed `17`; `2,781/2,880`, `96.56% ± 1.20 pp` 3-seed test mean).
- Final Test Aggregates (`results\evaluation\final_test_aggregates.csv`): `4a209c4c0b2adb2e0c167342b139b921058f7bc0263a18c0bdbf8b532db380f3` (`2,159` bytes).
- Phase 1/2 Augmentation Training Script (`src\training\stage4_augmentation.py`): `5120a36b0504fe79452673991e6e114cd174fd287ae4634b0074c863b58366c1`.

### Stages 01–10 (Audits, Literature, Gates, Initial XAI Method Audit, Stage 09/10 Reconciliation)
- Stage 01 Phase 2 Audit (`results\continuation\phase2_audit_2026-12-07_214e0a1\stage01_phase2_audit_report.md`): `e82299e3b197764421bffe02a5d77abad4fa5c764736bab83b9642e0584ba1ed` (`29,591` bytes).
- Stage 02 Twenty-Paper Evidence Table (`results\continuation\stage02_literature_audit_2026-12-07\twenty_paper_evidence_table.md`): `eaa12a53a301a4c0628b02440e61d06111127b943c04efffddcd245e8097871c` (`57,572` bytes).
- Stage 02 Six-Gap Matrix (`results\continuation\stage02_literature_audit_2026-12-07\six_gap_evidence_matrix.md`): `3d93aa7bd7c52c4baf988ea686a9e1cd11acb5a8774a03b45ac3ff6668840d28` (`21,457` bytes).
- Stage 03 Metric Ledger (`results\continuation\stage03_metric_reconciliation_2026-12-07\metric_reconciliation_ledger.md`): `a47b56af732e46711313196f7920910fe06296e183c8173d28e39b7e6467efdb` (`12,635` bytes).
- Stage 03 Tuning Stop/Go Memo (`results\continuation\stage03_metric_reconciliation_2026-12-07\tuning_stop_go_memo.md`): `4cb6537f84911fe169152c854b123a258eba791e272e4d393209ea9f9ea9ebbe` (`5,058` bytes).
- Stage 04 Pre-Edit Map & Implementation Report (`C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage04\results\continuation\stage04_backend_port_2026-12-07\`): `pre_edit_file_map.md` `5625004b82c0810abd6bb30b052e18fd8f261b85acd775ca2787280a29377d76`; `stage04_implementation_report.md` `777c72a241b20020d7c2df9d2555bcab6be07ed25dc8f92cd3745864628a1269`.
- Stage 05 Readiness Gates (`results\continuation\stage05_readiness_gate_2026-12-07\`): `patient_data_readiness_gates.md` `3fce4ccf62f4fdc5997c4558623ffec48536f3e855f57c018c8310b5e57ee663`; `stage05_decision_memo.md` `5610c5a02ac0e67e170b33bcf936e483d25024220c9e9ba344ef43806af8c0c5`.
- Stage 06 Experiment Gate (`results\continuation\stage06_experiment_gate_2026-12-07\stage06_experiment_gate_result.md`): `a02c9de521fc8084decccfd0f6e4ea280efea9184abc0524b6d81282406bff71` (`6,138` bytes).
- Stage 07 Reliability & External Gate (`results\continuation\stage07_reliability_external_gate_2026-12-07\`): `stage07_reliability_and_external_gate_report.md` `c8bd2015997b3fe0d35dd88c18357fa4b18eb6d951f9eea8d77560ef59392f13`; `frozen_analysis_manifest.json` `e05fb86163cc24ae67425b3d2133684cdd40a039c22a0d51a74763730117d443`.
- Stage 08 Grad-CAM Method Report (`C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage04\results\continuation\stage08_gradcam_validation_2026-12-07\`): `stage08_gradcam_method_report.md` `17e75b73a5b3284244be3e63e56df323e63d69358c3ac4720b0ee700dd85829f`; `gradcam_sanity_results.json` `21f698260efbad9901b81964e1e9089972c930c436210d34168298aff8f35dde`; `gradcam_sanity_table.csv` `1af91cd77b47599d84aed4e76ad04f40903703fd80407b4ec0fbcd8fef844fb2`.
- Stage 09 Final Evidence Package (`results\continuation\stage09_final_evidence_report_2026-12-07\`): `final_evidence_report.md` `a772a6eba1a59ebe077ce4528a9020e3c50e310aee8095edfcb746c39870e00c`; `claim_traceability_audit.md` `b9d804e9c3c35215997810495f2053a08cc7e5787ce4d9c1e8990e5f23a44f77`; `historical_records_erratum_2026-12-07.md` `43549b6cb53776981d8f868e9ff25c843b9147f8f5b5b57245a8031346371355`.
- Stage 10 Execution Audit (`results\continuation\stage10_execution_audit_2026-12-07\post_stage09_execution_audit.md`): `98d37ec94c3430117c2ffe9545a4568b358d963b4cf3d6d54e1a350db7c62bde` (`13,514` bytes).

### Stages 11–12 (Selected Backend Parity Port & Six-Gap Action Authorization)
- **Stage 11 Commit `ed6c9cb4ef03430764f41219c6f6386adddfa747`** (`C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage11`, branch `stage11-selected-backend`):
  - Changed files in commit: `src/api/app.py`, `src/models/resnet.py`, `src/inference/input_pipeline.py`, `src/inference/pipeline.py`, `src/inference/report_generator.py`, `src/explainability/gradcam.py`, `src/evaluation/verify_selected_checkpoint.py`, `src/evaluation/test_stage11_backend_contract.py`, `results/continuation/stage11_selected_backend_2026-12-07/stage11_backend_implementation_report.md`.
  - Report (`stage11_backend_implementation_report.md`): `2ae0da49bef808d7051be079909ad3b455d8eba38c86347be71ddf8af80dc28d` (`9,094` bytes).
  - Parity Script (`src\evaluation\verify_selected_checkpoint.py`): `91d808e287c5a4e3c720ac7c02b85b64cc92fe589962a64ee26b175bf38246a7` (`960/960` val match, `mean_abs_diff = 4.043259863877631e-05`).
  - Contract Test Suite (`src\evaluation\test_stage11_backend_contract.py`): `a1cca9085af60cbd41cd11a2e9f1fc8ed7d0d4bf6009be8f05213972d47e426b` (`6/6` passed in `4.076s`).
- Stage 12 Gap Action Plan (`results\continuation\stage12_gap_action_plan_2026-12-07\stage12_gap_action_plan_and_auth_memo.md`): `90ed09f0e8025cf6916fb361f11b08e74b2ae70d019a89be8154461ee27f1d7f` (`14,210` bytes).

---

## 3. Stages 13–15 GPU Run Registry & Hashes (21 Trained Runs + 1 Ensemble Eval; Zero Test Touch)

### Stage 13 — Architecture Comparison (`results\continuation\stage13_arch_comparison_2026-12-07\`)
- Training Script (`src\training\stage13_arch_benchmark.py`): `8981ac23b4f8e36f7990def55e28148148a4e234d01dcb19bdf52c04d25f8042`
- Frozen Protocol (`frozen_protocol.json`): `b10e5346d3684955710f28109f7ec5fc1d6030667f33e437e25d403249f228bf`
- Per-Run Metrics CSV (`stage13_per_run_metrics.csv`): `45cd3bd576690e7f0972f26e17d36868479989a6b6c8e88e45a19709e9603f20`
- Summary JSON (`stage13_comparison_summary.json`): `90aed81864ba4a5caf213abf6fb7ace913f0ff62eebf0d3184d01a3271a11ece`
- Report (`stage13_architecture_comparison_report.md`): `6a2185025697aa1b031876ccf75be27d1e2348322e522c22644738b53d586ff3`

| Run ID | Checkpoint SHA-256 | `run_manifest.json` SHA-256 | `val_predictions.csv` SHA-256 | `history.csv` SHA-256 |
|---|---|---|---|---|
| `resnet18_raw_rot5_seed17` | `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f` | `3cdc46206185920f01ad75ef6735a52a53536c8f6d66e304658abcdf0aee0955` | `d00c96d826a34d08d0aa5b132929335912d0a182ef9b8aab5c8b2910bb42773f` | `f480dad16cdc994c2de1dd4fa5410e7f3123f304afcaa9c625dedc11d399e228` |
| `resnet18_raw_rot5_seed42` | `806b1e01796c8ad33cd6b0cb9898bc29166991160fd94071da2c1c9fedbc746e` | `0ab9d7f6a24a89eb427089dee2b58b38a378999b377551b8005d39953d45859d` | `ba7514fda496a129a8f1d33d5ce7cfd897f13e9d30d5319e255c811d4b64fef1` | `b045432d42d4d9120513df92a750b4be256e98ee6fabbc4daf42c9798c93cd28` |
| `resnet18_raw_rot5_seed2026` | `00182fbb7e72f6830d66f18e5614e2b1327fe6c3718330732c38b9925e709ad7` | `b957a1966ed979b11a41fa01ecbfa3ed7d842ce338b8fe473175b1f5e2963fd3` | `ff9385ea4d3d7e8090a5b17d4149507aaa6796c653256d8d12668769a7207779` | `37a5a8a4973bfc39a7f429ad707c510271311ce33dc657fe8e697cad952fd1ee` |
| `efficientnet_b0_raw_rot5_seed17` | `0042fd75db1bde328ff56308528ca6e3a01eda2593ba546df38ed8eda01556e2` | `a90e4f3fc0743f4dfd64c7bbef14815e424952bdee17070ba651a791eeba5f86` | `82c36897c83f0e2d59ee1d8bdf80873eaf633a0dc9654abfb736a6b7b46ed976` | `ddbe2aba0722c6f45bccdc785a269fc36558a09ffdf99d8c18d92c3ff6b74dde` |
| `efficientnet_b0_raw_rot5_seed42` | `96c7207b349d2d4b4723cf7f4c7f53669e23c242a7e5cada351c2b4f1b1f60a8` | `50a41824c1b83cc4a9efb313e0f48a151252769c68bc2ecc0dc2eecc39525f2e` | `e5f98e85ef5e06974196aaa342aa0e446664e3ac726c2615b7e6edf14dc8221b` | `89c83ab884a0ec0f0604fab791b7fa973252aea618e6d5ecd01db0e15d511a87` |
| `efficientnet_b0_raw_rot5_seed2026` | `c37d9683eebc3f383ff03ff3183403ee7bf10b33d8bd99bf1aad6f189f2eff20` | `2aa30ea2da34aad7965927343622d6ee9b028d2f551a6772f2a5c80c4b6edc4e` | `09d4eb2efa2bdca9e5789b220e0354475cb23258cc46a85105833a01ffff35aa` | `1b666f32642cce46ab1e4005ac734d189a828db734e7138c9d557182221d85b1` |
| `swin_t_raw_rot5_seed17` | `8af4056e92fa5310c8b10ff8bd9c8b5afaa68c3beae5fc839b26d45cd5766ded` | `281c37438221f1218d201a36413d680622ec7e892bfe44383df03a8d5f1ae6e8` | `cba52a445a0c9269c1c1c6907580aa49ca807cb0d294820256c19d3bc256c315` | `61228ed8813cb816f7ffe6898afb25e0e0809072e76f99bede34e79618d13f1b` |
| `swin_t_raw_rot5_seed42` | `3e23c7174b1f6dd458e9432d2b08d8a9b94e668f2bfdee2fee924cd8d5e9a57b` | `5ee28bcef3344930e6ed1864893534ea6cb29696d517788959d199da39882a6f` | `aada0224cfac2180b53b5bff63e4cdc8143bfbbc44a181e5f79fbfc7f6260c16` | `da9b02dba1e008d1b6e720dd108876f552b2bcf9d1ed63615861899e6e2e10da` |
| `swin_t_raw_rot5_seed2026` | `28dc83f1b16959ddcede4e483f9a6790ab5bb5d13dbe228f4528c1879514c40b` | `8d0b21996136d8ae55af48976ccb8dff31da5aa555a294e237c975f2dc38b787` | `5bd2dc7fedbde8f1b664926dff2e4d23d68924724172fd0231ba9cc9b4f72058` | `b44bff75f2cce3176b6e76f3c38dea1dbab5e96bd46575962e554a13c2b250da` |

### Stage 14 — Augmentation Ablation (`results\continuation\stage14_aug_ablation_2026-12-07\`)
- Training Script (`src\training\stage14_aug_benchmark.py`): `9e1e28ce4f83092cd039fc2bf0e6fc46bcf597c8cd4242b06d5e67cf43a9cfdf`
- Frozen Protocol (`frozen_protocol.json`): `b75d0e49aa25f352f6c10c547f6f9b61e913a05c40567c284055dec92b7bea24`
- Per-Run Metrics CSV (`stage14_per_run_metrics.csv`): `e57b28ad4fb76546065ab524a6424e7e30ea2edd344a4503baba83a71552952a`
- Summary JSON (`stage14_comparison_summary.json`): `5d88396f42c7fb52bd5ff5f0208d69684bd03d2acc739dfa626898f4eb230d3a`
- Report (`stage14_augmentation_ablation_report.md`): `3333dce4dbf2a571b2addcf5b776abcfa9bb6f86ea21e2ec2b92bcaa3e726ddf`

| Run ID | Checkpoint SHA-256 | `run_manifest.json` SHA-256 | `val_predictions.csv` SHA-256 | `history.csv` SHA-256 |
|---|---|---|---|---|
| `resnet18_raw_rot5_bcg06_seed17` | `94b85f7d7110cca1f06b9ed3236b3a11982c19431914c117206cf4c2fe457aa3` | `2919b725b2242bfa1d462de52e45fdf3978276666daff5b09f8515c53e2e84ec` | `d0bb1d8d2e6356002f873db4a1764065736cda6e5e753e82d6a21b34c0a8e397` | `bf468a38c75d9f130ccd9158201cc4c1035b3fc20ebd37b46a9d33675c821aca` |
| `resnet18_raw_rot5_bcg06_seed42` | `fe86009f1c901a4a9c7e39be973d2c243ca289c6330344eb6da10f9abdb8f120` | `fd914fb33b5e0d5dcdc13a6d10ced9628fed5e77325275728369c100f7c5d0c0` | `d8a01779a9d4f06ef79d6701f8d82bc1e4fad0fcb35cdd2e5dc45835a03ce972` | `7240330fd4f8d0b21511e152a266da116750349584d4b6c97f5998103f146508` |
| `resnet18_raw_rot5_bcg06_seed2026` | `36d400c9865a0c370851e329bafd4883f019f6a55f09cd9b84632582026a6e03` | `de3d8050989721047069c1e1834fd2f3461f3844ff4f55c1132126fadb32dcf9` | `f55895052969c8db7110c4649d6b7e22e7bd6137079fd6f23faaebb3835e204a` | `ab7266e46ffce0833cf7ae62ed9a3f02d841ab09e3f4a7ccb9bd89c8959ecab1` |

### Stage 15 — Optimization & Soft-Voting Seed Ensemble (`results\continuation\stage15_opt_ensemble_2026-12-07\`)
- Training Script (`src\training\stage15_opt_benchmark.py`): `8aea100222cc84d707ecdfdf900e3ffb1ca8384e49eeb8153049060e702ae781`
- Frozen Protocol (`frozen_protocol.json`): `1235cf6b2ed7d85f146aef87b982db2612de67a1191b1e3c1d105e5eeadd8fcd`
- Per-Run Metrics CSV (`stage15_per_run_metrics.csv`): `5105e3d2597c2992760c1cbc4fae57c1e809229f490650fa4f2f6a31618d3c91`
- Summary JSON (`stage15_comparison_summary.json`): `6bd1e1fa704ecf823ed8abe696e195a7a22036f3095952d4f1fd7e7e81cfd967`
- Report (`stage15_optimization_and_ensemble_report.md`): `85eb8a0694f386a564cb26777e99488da54c4f64d0265b13dc325e304c28ef1c`
- Ensemble Predictions (`armA_adamw_cosine_seed_ensemble_val_predictions.csv`): `7ca229b986d9e7e4149884ccd417b7decb5ce2145a662409708db8c4fe2a30c1`

| Run ID | Checkpoint SHA-256 | `run_manifest.json` SHA-256 | `val_predictions.csv` SHA-256 | `history.csv` SHA-256 |
|---|---|---|---|---|
| `ctrl_valloss_seed17` | `6396b6c190afaaa775f16808f98e7cc65c62bac4c6827e0c5c2d8fd4ea305c5f` | `f05477f55097cbbc31f7c2ee1ba4f55032b5db0a3511612cd8dea9f4fa044dce` | `89001e77deb1598dbaa72bbcb8bedf5c20299d2bc0b702e61550c875d4d9b37d` | `c94b32aab2d1f9b3a29073c7d8f9575f935e238c652e21d7d4df90b2818b6788` |
| `ctrl_valloss_seed42` | `806b1e01796c8ad33cd6b0cb9898bc29166991160fd94071da2c1c9fedbc746e` | `1c5fa770afc6e469aeed31492a2e42bab0c7e59f1ffe393b7984b635e7a95610` | `acca01caf4a392e8e3ba4414fbe70a853e3c06c6573f4b47d7dc03c8b94aff31` | `6c27baeebf38d15ffc14d6bc46bfa600b18b6ba627a2cf443c0e142a9c30dd50` |
| `ctrl_valloss_seed2026` | `1395ab955c3717381d3498f969025d1b9b157b40a56a24d4b924e397a9049ed8` | `07dedee722ba8b171a0f54b8bd30227d694c762f074a26e107331947642b95b2` | `b5b06ce146c49e5d8a64b93165c635d3f4421c79e3d4a08b351433c737d42bc9` | `75022feeb1ad87635cad4be6fc4d0c918eee2c8164f9bac7b24f075a64472aa7` |
| `armA_adamw_cosine_seed17` | `acc928d2c604b67fdf5a658ed79733eee339b49d15a1be347a9bd4d41c55f343` | `0e4779934fa5d8fa3b350c54b1191b2b21eab7aa5eac5ae590ca911fd2a9a5b5` | `716b48eee3ad47433808b3daa4bbe4c4c5da232f3f10ddbd74b030aff9e968ec` | `8637fe13ace59ccb77098d35b967fabb45bc9cf641c2604c25ad3cb452dd0f3a` |
| `armA_adamw_cosine_seed42` | `1d21e2a46ed9215e8a369caab7dbe4a04ea78d0eb2b4914359dc375f10189e4f` | `4ca3f5acdf6fe3e55617babd51939dd2ddac5316cf08c4d1fed7e61ca8302a76` | `2eee0e04454916c49a53bee3b7346e6945f92375aac00e45dbfdd92bea412f02` | `dcd2653640d257fdb043d37c3722d51c71ea6fe9b30f97a358906f579acf5499` |
| `armA_adamw_cosine_seed2026` | `f1400738c605dff7462a0ce6a1cc4eb52fbf55c60e9ec09c126de7b84e88b92d` | `785a1d7ae3ed6aa8a6719dec11f5c7c870fd5aa9d5cc3b667c9006ac7b0b13ec` | `f40c120e64f074b70822725e296f77c64d398be89192b82c250ada2f86ce6cf3` | `42e53c67aaf5a32160958477181e1cb5a68e3ea90b142dba1df6948795ea8499` |
| `armB_ls005_seed17` | `8d6e218dac1769da6487064ca2b0bb842462aad8a5d4c6cd8561f7ffb3cf7e24` | `61a587f8ca13c9f51b5618c247a4bb988be21b395020dcf338a16bcad15f3115` | `c3ff8fa65aa794162de6faa7ae970f856edb809b162f0f26ca8780ebcfdf4a7d` | `bf65527b7dee4f1d2599dabd717944ea9ed2708505a0f32cf1f286bbc7053229` |
| `armB_ls005_seed42` | `da4384c0f8484ea911732782803ac542074568da22f5ca6a698c90431640e0a2` | `71ccdf0de714d3529f613fc505d06997dc7c0e0c49211af12f70d912962117e8` | `7d22a633f3fdf56f06ecb29ea2743d7b6259a232d8ed74110ed7aa9c2361f96c` | `7a46eb5dad03a20b77a87e98eac0e5d81e04623031b11c0e6bd867e9226e9c41` |
| `armB_ls005_seed2026` | `78513e75c9359a6b137d60e073c664914dddab47335c007187299c4fb49442c8` | `c2bc0a2a684eeef9ee9936de302a9dbc5d019ee34fa488f521eba42dd3abaa83` | `ef63cf750acaacedd5ab794c91c84c85b204d86da1c3978fac1ed60b64871db2` | `a4ff6b85db90004769a29d9243c0c4e31c6a5ab6c98f3fde8dabf890c7640bbe` |

### Stage 16 — Final Continuation Deliverables (`results\continuation\stage16_final_continuation_report_2026-12-07\`)
- Final Report (`stage16_final_report.md`): `2e428257faa831461602b7d8883f1d5799cd0ff7b3819d4e1dc18edac1313544` (`23,854` bytes)
- Evidence Index (`stage16_evidence_index.md`): self-referential index (current file).

---

## 4. Claim-to-Source Traceability Summary

| Report Claim | Exact Primary Evidence Source(s) |
|---|---|
| `stage11-selected-backend` verified `960/960` parity & `6/6` contract tests; `main` untouched | `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-stage11\results\continuation\stage11_selected_backend_2026-12-07\stage11_backend_implementation_report.md`; commit `ed6c9cb4ef03430764f41219c6f6386adddfa747`; `verify_selected_checkpoint.py`; `test_stage11_backend_contract.py` |
| Stage 13 retained `resnet18` (`2,791/2,880` = `96.91% ± 1.11 pp`), rejected `efficientnet_b0` & `swin_t`, `timm` absent | `stage13_architecture_comparison_report.md`, `stage13_per_run_metrics.csv`, `stage13_comparison_summary.json`, `frozen_protocol.json` |
| Stage 14 rejected `±6%` jitter `candA` (`2,795/2,880` = `97.05% ± 0.22 pp`, Macro-F1 `97.42%`), excluded MixUp | `stage14_augmentation_ablation_report.md`, `stage14_per_run_metrics.csv`, `stage14_comparison_summary.json` |
| Stage 15 exploratory `armA_adamw_cosine` (`2,847/2,880` = `98.85% ± 0.38 pp`) & 3-seed ensemble (`956/960` = `99.58%`) on reused val; `armB` rejected (`2,711/2,880` = `94.13% ± 1.01 pp`, Mod F1 `0.33–0.36`) | `stage15_optimization_and_ensemble_report.md`, `stage15_per_run_metrics.csv`, `stage15_comparison_summary.json`, `armA_adamw_cosine_seed_ensemble_val_predictions.csv` |
| Historical pre-consulted internal holdout (`936/960` = `97.50%` Seed 17; `2,781/2,880` = `96.56% ± 1.20 pp` 3-seed mean; `906/960` = `94.38%` baseline) | `results\evaluation\final_accuracy_evaluation_report.md`, `results\evaluation\final_test_aggregates.csv`, `results\audit\data_audit_report.md` |
| Six research gaps, `543` equal coarse dHash similarity flags, `0.1042 pp` step, and `n = 2,995,731` binomial boundary | `stage12_gap_action_plan_and_auth_memo.md`, `data_audit_report.md`, `stage07_reliability_and_external_gate_report.md`, `stage16_final_report.md` |
