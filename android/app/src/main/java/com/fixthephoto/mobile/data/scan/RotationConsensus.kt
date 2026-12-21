package com.fixthephoto.mobile.data.scan

import com.fixthephoto.mobile.domain.DirectionEvidence

/** Scores are input angles. Return a clockwise correction only after undoing
 * each probe's counterclockwise rotation. Never break a weak tie by class order. */
internal object RotationConsensus {
    data class Vote(val degrees: Int, val score: Double, val source: DirectionEvidence)

    private fun average(rows: List<FloatArray>, step: Int): DoubleArray {
        require(rows.isNotEmpty() && rows.all { it.size == 4 && it.all(Float::isFinite) })
        return DoubleArray(4) { k ->
            rows.indices.sumOf { i -> rows[i][(k - i * step) and 3].toDouble() } / rows.size
        }
    }

    fun decide(global: List<FloatArray>, tiles: () -> List<FloatArray>): Vote? {
        require(global.size == 8)
        val center = average(global.take(4), 1)
        val page = average(global.drop(4), 1)
        val whole = DoubleArray(4) { (page[it] + center[it]) / 2 }
        val top = whole.indices.maxBy { whole[it] }
        fun vote(k: Int, score: Double, source: DirectionEvidence) = Vote((360 - 90*k)%360, score, source)
        if (minOf(center[top], page[top]) >= .70) {
            return vote(top, whole[top], DirectionEvidence.Whole)
        }

        // Sparse pages often contain empty patches. Pair each patch with its
        // inverse so an orientation bias on blank paper cannot win a vote.
        val patches = tiles()
        require(patches.size == 18)
        val local = DoubleArray(4) { k ->
            (0..8).sumOf { i ->
                (patches[i][k].toDouble() + patches[i+9][(k+2)%4]) / 2
            } / 9
        }
        val region = local.indices.maxBy { local[it] }
        val blended = DoubleArray(4) { (whole[it] + local[it]) / 2 }
        val best = blended.indices.maxBy { blended[it] }
        val margin = blended[best] - blended.indices.filter { it != best }.maxOf { blended[it] }
        return when {
            local[region] >= .62 && whole[top] < .70 ->
                vote(region, local[region], DirectionEvidence.Tiles)
            blended[best] >= .48 && margin >= .20 && minOf(local[best], whole[best]) >= .28 ->
                vote(best, blended[best], DirectionEvidence.Tiles)
            else -> null
        }
    }
}
