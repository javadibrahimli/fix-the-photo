package com.fixthephoto.mobile.ui

import com.fixthephoto.mobile.R

internal val galleryTitle = R.string.demo_title
internal val galleryHint = R.string.demo_hint
internal fun galleryItems() = listOf(
    Triple(R.drawable.sample_perspective, R.string.demo_a, "sample_perspective.jpg"),
    Triple(R.drawable.sample_texture, R.string.demo_b, "sample_texture.jpg"),
    Triple(R.drawable.sample_turn, R.string.demo_c, "sample_turn.jpg"),
    Triple(R.drawable.sample_screen, R.string.demo_d, "sample_screen.jpg")
)
