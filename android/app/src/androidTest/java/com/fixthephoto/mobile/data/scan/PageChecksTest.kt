package com.fixthephoto.mobile.data.scan

import androidx.test.platform.app.InstrumentationRegistry
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.random.Random
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.opencv.android.OpenCVLoader
import org.opencv.core.MatOfByte
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc

class PageChecksTest {
    @Before fun load() { assertTrue(OpenCVLoader.initLocal()) }

    @Test fun screenRejectsUniformSceneAndRecoversDarkSurround() = Mats().use {
        val width = 800
        val height = 600
        val gray = it.mask(height, width) { false }.apply { setTo(Scalar.all(44.0)) }
        val expected = quad(214, 235, 588, 238, 585, 373, 213, 369)
        Imgproc.fillConvexPoly(gray, it.points(expected), Scalar.all(242.0))
        val empty = it.mask(height,width) { false }
        assertTrue(screenWindow(empty,empty,EmptyCoroutineContext).isEmpty())
        for (y in 252 until 360 step 24) {
            for (x in 228 until 565 step 68) {
                Imgproc.putText(gray, "123", Point(x.toDouble(), y.toDouble()), Imgproc.FONT_HERSHEY_SIMPLEX, 0.42, Scalar.all(80.0), 1)
                Imgproc.line(gray, Point(x.toDouble(), y + 4.0), Point(x + 55.0, y + 4.0), Scalar.all(100.0), 1)
            }
        }
        assertTrue(iou(it, screenWindow(gray, empty, EmptyCoroutineContext), expected) > 0.97)
    }

    @Test fun lawsSeparatesSmoothPaperFromTexturedBackground() = Mats().use {
        val width = 720
        val height = 530
        val random = Random(10)
        val gray = it.mask(height, width) { false }
        gray.put(0, 0, ByteArray(width * height) { (205 + (0..5).sumOf { random.nextInt(-9, 10) }).toByte() })
        val expected = quad(120, 100, 602, 140, 563, 462, 99, 421)
        Imgproc.fillConvexPoly(gray, it.points(expected), Scalar.all(205.0))
        for (y in 170 until 370 step 26) {
            Imgproc.putText(gray, "Test chart", Point(165.0, y.toDouble()), Imgproc.FONT_HERSHEY_SIMPLEX, 0.7, Scalar.all(80.0), 2)
        }
        val (sources, smooth) = it.laws(gray,180.0) { _, _ -> }
        assertEquals(8,sources.size)
        assertTrue(smooth[390*width+340])
        assertTrue((0 until 50*width).count { smooth[it] } < 10*width)
    }

    @Test fun clippedPageUsesTwoImageFrameSides() = Mats().use {
        val width = 700
        val height = 500
        val paper = it.mask(height, width) { false }
        val expected = quad(0, 55, 699, 95, 699, 451, 0, 420)
        Imgproc.fillConvexPoly(paper, it.points(expected), Scalar.all(255.0))
        val blur = it.mat()
        Imgproc.GaussianBlur(paper, blur, Size(5.0, 5.0), 1.0)
        val edges = it.mat()
        Imgproc.Canny(paper, edges, 20.0, 50.0)
        val found = PageChecks(paper, BooleanArray(width * height)).clipped(blur, edges, listOf(paper), EmptyCoroutineContext)
        assertTrue("Found: $found", iou(it, found, expected) > 0.95)
        assertEquals(2, found.count { p -> p.x == 0.0 })
        assertEquals(2, found.count { p -> p.x == 699.0 })
    }

    @Test fun vetoNeedsIsolatedOppositeContactsAndWeakEvidence() = Mats().use {
        val width = 600
        val height = 500
        val gray = it.mask(height, width) { false }
        val isolated = quad(70, 0, 540, 144, 455, 499, 60, 408)
        val clipped = quad(0, 75, 599, 84, 599, 451, 0, 422)
        val checks = PageChecks(gray, BooleanArray(width * height))
        val weak = FloatArray(width * height) { 25f }
        assertTrue(checks.rejectsSurface(isolated, weak))
        assertTrue(!checks.rejectsSurface(clipped, weak))
        assertTrue(!checks.rejectsSurface(isolated, FloatArray(width * height)))
    }

    @Test fun documentVoteRecognisesUpsideDownSheet() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val bytes = InstrumentationRegistry.getInstrumentation().context.assets.open("fixtures/sample_turn.jpg").use { it.readBytes() }
        Mats().use { scope ->
            val input = scope.own(Imgcodecs.imdecode(scope.own(MatOfByte(*bytes)),Imgcodecs.IMREAD_COLOR))
            assertEquals(180,DocumentVote(context).detect(input)?.degrees)
        }
    }

    @Test fun bundledDocAlignerRunsOnDevice() = Mats().use {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val bytes = instrumentation.context.assets.open("docaligner-reference.jpg").use { it.readBytes() }
        val input = it.own(Imgcodecs.imdecode(it.own(MatOfByte(*bytes)), Imgcodecs.IMREAD_COLOR))
        val corners = NeuralPage(instrumentation.targetContext).detect(input, EmptyCoroutineContext)
        assertNotNull("ONNX runtime and model are available", corners)
        assertEquals(4, corners?.size)
        assertTrue(convex(checkNotNull(corners)))
    }

    private fun quad(vararg xy: Int) = xy.toList().chunked(2).map { Point(it[0].toDouble(), it[1].toDouble()) }

    private fun iou(scope: Mats, a: List<Point>, b: List<Point>): Double {
        if (a.isEmpty()) return 0.0
        val first = scope.floatPoints(a)
        val second = scope.floatPoints(b)
        val area = Imgproc.intersectConvexConvex(first, second, scope.mat())
        return area / (Imgproc.contourArea(first) + Imgproc.contourArea(second) - area)
    }
}
