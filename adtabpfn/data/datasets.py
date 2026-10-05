"""The 47 ADBench "Classical" datasets the paper evaluates on.

This is the full classical suite, not a selection.  ``PAPER_47`` is the
canonical order used everywhere in this repository: sorted by the numeric
prefix ADBench itself assigns, so that a job-array index maps to a fixed
(dataset, seed) cell.

``WIDE`` lists the nine datasets with more than 50 raw features.  Only three of
them (``9_census``, ``17_InternetAds``, ``36_speech``) exceed the 200-column cap
that ZEN and FOCUS apply; see ``adtabpfn.methods.tabpfn_ft.cap_wide_features``
and Appendix A.3 of the paper.  Every other method reads every column.
"""

PAPER_47 = [
    "1_ALOI",
    "2_annthyroid",
    "3_backdoor",
    "4_breastw",
    "5_campaign",
    "6_cardio",
    "7_Cardiotocography",
    "8_celeba",
    "9_census",
    "10_cover",
    "11_donors",
    "12_fault",
    "13_fraud",
    "14_glass",
    "15_Hepatitis",
    "16_http",
    "17_InternetAds",
    "18_Ionosphere",
    "19_landsat",
    "20_letter",
    "21_Lymphography",
    "22_magic.gamma",
    "23_mammography",
    "24_mnist",
    "25_musk",
    "26_optdigits",
    "27_PageBlocks",
    "28_pendigits",
    "29_Pima",
    "30_satellite",
    "31_satimage-2",
    "32_shuttle",
    "33_skin",
    "34_smtp",
    "35_SpamBase",
    "36_speech",
    "37_Stamps",
    "38_thyroid",
    "39_vertebral",
    "40_vowels",
    "41_Waveform",
    "42_WBC",
    "43_WDBC",
    "44_Wilt",
    "45_wine",
    "46_WPBC",
    "47_yeast",
]

# The nine datasets with more than 50 raw features.
WIDE = [
    "3_backdoor",
    "5_campaign",
    "9_census",
    "17_InternetAds",
    "24_mnist",
    "25_musk",
    "26_optdigits",
    "35_SpamBase",
    "36_speech",
]

# The three datasets wider than the 200-column cap ZEN and FOCUS apply.
CAPPED = ["9_census", "17_InternetAds", "36_speech"]

# Two small datasets, used by the smoke test in the README.
SMOKE = ["14_glass", "45_wine"]

SEEDS = [0, 1, 2, 3, 4]

assert len(PAPER_47) == 47
assert set(CAPPED) <= set(WIDE) <= set(PAPER_47)
