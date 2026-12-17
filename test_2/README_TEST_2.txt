TEST_2 — External OASIS-1 Brain MRI Verification Set (48 Jumbled Slices)
=======================================================================

Source: HuggingFace public dataset 'pzarzycki/mri-oasis-1-ixi-pre'
        (derived from OASIS-1 3D T1-weighted FSL brain-extracted volumes + oasis_cross-sectional.csv)
Citation: Marcus et al. (2007), Open Access Series of Imaging Studies (OASIS).

Folders:
  1. jumbled/          -> 48 shuffled PNG MRI slices (mri_01.png .. mri_48.png) with NO class labels.
                          Upload any of these in the live app at http://127.0.0.1:8000.
  2. original_labeled/ -> Same 48 images organized into the 4 original CDR-mapped class folders
                          (Non_Demented CDR=0, Very_Mild_Demented CDR=0.5,
                           Mild_Demented CDR=1, Moderate_Demented CDR=2) with OASIS IDs & jumbled pair name.
  3. ANSWER_KEY.csv    -> Complete mapping table from mri_XX.png -> ground truth class, CDR, MMSE, age, z-slice.

Independence check: Verified 0 SHA-256 byte matches against all 6,400 images in Dataset/ and 0 edits to test_images/.
Note on OASIS-1 origin: The 2 CDR=2 Moderate subjects in OASIS-1 are OAS1_0308_MR1 and OAS1_0351_MR1 (6 slices each = 12),
while CDR=0, 0.5, and 1 use 6 distinct OASIS-1 subjects x 2 axial slices each (12 per class).
