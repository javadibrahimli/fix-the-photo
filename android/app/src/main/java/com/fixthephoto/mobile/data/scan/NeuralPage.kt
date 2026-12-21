package com.fixthephoto.mobile.data.scan

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import android.content.Context
import java.io.File
import java.io.IOException
import java.nio.FloatBuffer
import kotlin.coroutines.CoroutineContext
import kotlinx.coroutines.ensureActive
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/** Optional, entirely on-device DocAligner FastViT fallback. */
internal class NeuralPage(private val context: Context) {
    private val session: OrtSession by lazy {
        val directory = File(context.noBackupFilesDir, "docaligner")
        if (!directory.isDirectory && !directory.mkdirs()) throw IOException("Unable to create model directory")
        val model = File(directory, "fastvit-sa24-256.onnx")
        if (!model.isFile || model.length() != ASSET_BYTES) {
            val temporary = File.createTempFile("fastvit-", ".onnx", directory)
            try {
                context.assets.open(ASSET).use { source ->
                    temporary.outputStream().use { target -> source.copyTo(target) }
                }
                if (temporary.length() != ASSET_BYTES || !temporary.renameTo(model)) throw IOException("Unable to save model")
            } finally {
                temporary.delete()
            }
        }
        OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(2)
            options.setInterOpNumThreads(1)
            OrtEnvironment.getEnvironment().createSession(model.path, options)
        }
    }

    /** Null represents an unavailable runtime. An empty list is a rejected prediction. */
    fun detect(image: Mat, job: CoroutineContext): List<Point>? = try {
        Mats().use { scope ->
            val resized = scope.mat()
            Imgproc.resize(image, resized, Size(256.0, 256.0), 0.0, 0.0, Imgproc.INTER_LINEAR)
            val pixels = resized.bytes()
            val plane = 256 * 256
            val input = FloatArray(3 * plane) { pixels[it % plane * 3 + it / plane].unsigned() / 255f }
            job.ensureActive()
            val model = session
            OnnxTensor.createTensor(OrtEnvironment.getEnvironment(), FloatBuffer.wrap(input), longArrayOf(1, 3, 256, 256)).use { tensor ->
                model.run(mapOf("img" to tensor), setOf("heatmap")).use { outputs ->
                    job.ensureActive()
                    val heatmap = outputs[0] as? OnnxTensor ?: return emptyList()
                    val shape = heatmap.info.shape
                    if (shape.size != 4 || shape[0] != 1L || shape[1] != 4L) return emptyList()
                    val rows = shape[2].toInt()
                    val cols = shape[3].toInt()
                    val values = heatmap.floatBuffer
                    val points = List(4) {
                        val data = FloatArray(rows * cols).also { values.get(it) }
                        heatmapPeak(data, rows, cols, image.cols(), image.rows()) ?: return emptyList()
                    }
                    if (!convex(points) || Imgproc.contourArea(scope.floatPoints(points)) < 0.05 * image.total()) emptyList()
                    else order(points)
                }
            }
        }
    } catch (_: OrtException) {
        null
    } catch (_: IOException) {
        null
    } catch (_: LinkageError) {
        null
    }

    private fun heatmapPeak(values: FloatArray, rows: Int, cols: Int, width: Int, height: Int): Point? =
        Mats().use { scope ->
            val heat = scope.own(Mat(rows, cols, CvType.CV_32F)).also { it.put(0, 0, values) }
            Imgproc.resize(heat, heat, Size(width.toDouble(), height.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            Imgproc.threshold(heat, heat, 0.3, 1.0, Imgproc.THRESH_TOZERO)
            val mask = scope.mat()
            heat.convertTo(mask, CvType.CV_8U, 255.0)
            Imgproc.threshold(mask, mask, 0.0, 255.0, Imgproc.THRESH_BINARY or Imgproc.THRESH_OTSU)
            val ranked = scope.contours(mask, Imgproc.RETR_EXTERNAL).filter { it.total() >= 3 }
                .map { Imgproc.moments(it) }.sortedByDescending { it.m00 }
            val best = ranked.firstOrNull() ?: return null
            if (ranked.getOrNull(1)?.m00 == best.m00 || best.m00 == 0.0) null
            else Point(best.m10 / (best.m00 + 1e-5), best.m01 / (best.m00 + 1e-5))
        }

    private companion object {
        const val ASSET = "docaligner/fastvit-sa24-256.onnx"
        const val ASSET_BYTES = 83084930L
    }
}
