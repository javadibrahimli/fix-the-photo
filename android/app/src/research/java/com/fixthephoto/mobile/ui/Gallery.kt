package com.fixthephoto.mobile.ui

import com.fixthephoto.mobile.R

internal val galleryTitle = R.string.samples
internal val galleryHint = R.string.sample_hint
internal fun galleryItems() = listOf(
    Triple(R.drawable.wilddoc_tablevqa_vwtq_1_1416, R.string.sample_a, "TableVQA-vwtq-1-1416.jpg"),
    Triple(R.drawable.wilddoc_chartqa_test_augmented_4_2261, R.string.sample_b, "ChartQA-test_augmented-4-2261.jpg"),
    Triple(R.drawable.wilddoc_chartqa_test_augmented_1_1424, R.string.sample_c, "ChartQA-test_augmented-1-1424.jpg"),
    Triple(R.drawable.wilddoc_tablevqa_fintabnetqa_2_122, R.string.sample_d, "TableVQA-fintabnetqa-2-122.jpg")
)
