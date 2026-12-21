package com.fixthephoto.mobile.data.scan

import com.fixthephoto.mobile.domain.DirectionEvidence
import org.junit.Assert.*
import org.junit.Test

class RotationConsensusTest {
    private fun peak(k: Int) = FloatArray(4) { if (it == (k and 3)) .94f else .02f }
    private fun global(k: Int) = List(8) { peak(k - it) }
    private fun flat(n: Int) = List(n) { FloatArray(4) { .25f } }

    @Test fun correctsAllFourInputAnglesWithoutTileWork() {
        for (k in 0..3) {
            val result = RotationConsensus.decide(global(k)) { error("Unnecessary tile work") }
            assertEquals((360 - 90*k)%360, result?.degrees)
            assertEquals(DirectionEvidence.Whole, result?.source)
        }
    }

    @Test fun blankOrTiedPagesNeverTriggerInversion() {
        assertNull(RotationConsensus.decide(flat(8)) { flat(18) })
        assertNull(RotationConsensus.decide(global(0).take(4) + global(2).take(4)) { flat(18) })
    }

    @Test fun tileBiasCancelsWhenTheSameClassWinsOnBothViews() {
        assertNull(RotationConsensus.decide(flat(8)) { List(18) { peak(2) } })
    }

    @Test fun invertedSparsePageCanBeRecoveredByPairedTiles() {
        val result = RotationConsensus.decide(flat(8)) { List(9) { peak(2) } + List(9) { peak(0) } }
        assertEquals(180, result?.degrees)
        assertEquals(DirectionEvidence.Tiles, result?.source)
    }

    @Test fun replayAllHandwritingPairs() {
        val file = java.io.File("src/test/resources/rotation-scores.csv")
        assertTrue("Missing model replay data", file.isFile)
        val rows = file.readLines().drop(1)
        assertEquals(344, rows.size)
        var falseTurns = 0
        var recovered = 0
        val seen = mutableSetOf<Pair<Int, Int>>()
        for (line in rows) {
            val fields = line.split(',')
            val page = fields[0].toInt()
            val angle = fields[1].toInt()
            assertTrue(page in 0..171 && angle in listOf(0, 180))
            assertTrue(seen.add(page to angle))
            val scores = fields.drop(3).map(String::toFloat).chunked(4).map { it.toFloatArray() }
            val vote = RotationConsensus.decide(scores.take(8)) { scores.drop(8) }
            if (page >= 32 && angle == 0 && (vote?.degrees ?: 0) != 0) falseTurns++
            if (page >= 32 && angle == 180 && vote?.degrees == 180) recovered++
            assertEquals(fields.take(2).toString(), fields[2].toInt(), vote?.degrees ?: -1)
        }
        assertEquals(0, falseTurns)
        assertTrue(recovered >= 135)
    }
}
