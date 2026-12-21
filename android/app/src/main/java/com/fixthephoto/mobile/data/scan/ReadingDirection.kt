package com.fixthephoto.mobile.data.scan

import android.content.Context
import androidx.annotation.Keep
import com.fixthephoto.mobile.domain.DirectionEvidence
import java.io.File
import java.io.IOException
import kotlin.coroutines.CoroutineContext
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.opencv.core.Mat
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

internal data class ReadingTurn(val degrees: Int, val evidence: DirectionEvidence)

internal class ReadingDirection(private val context: Context) {
    suspend fun detect(input: Mat, job: CoroutineContext): ReadingTurn? {
        val bridge = try {
            TesseractBridge
        } catch (_: LinkageError) {
            null
        }
        if (bridge != null) {
            val script = withContext(Dispatchers.IO) { dataDirectory("osd") }
            if (script != null) {
                scriptRotation(bridge, input, script, job)?.let { return it }
                job.ensureActive()
            }
            val (count, _) = TextGeometry.characterScale(input)
            if (count >= 30) {
                val english = withContext(Dispatchers.IO) { dataDirectory("eng") }
                if (english != null) {
                    readabilityRotation(bridge, input, english, job)?.let { return it }
                    job.ensureActive()
                }
            }
        }
        return null
    }

    private fun scriptRotation(bridge: TesseractBridge, input: Mat, directory: File, job: CoroutineContext): ReadingTurn? {
        job.ensureActive()
        val handle = bridge.open(directory.path, osd = true)
        if (handle == 0L) return null
        try {
            return Mats().use { scope ->
                val gray = scope.gray(scope.resized(input, 1800))
                val result = bridge.orientation(handle, gray.bytes(), gray.cols(), gray.rows()) ?: return null
                job.ensureActive()
                val degrees = result[0].roundToInt()
                if (result[1] >= 15f && degrees in QUARTER_TURNS) ReadingTurn(degrees, DirectionEvidence.Script)
                else null
            }
        } finally {
            bridge.close(handle)
        }
    }

    private fun readabilityRotation(bridge: TesseractBridge, input: Mat, directory: File, job: CoroutineContext): ReadingTurn? =
        Mats().use { scope ->
            val preview = scope.resized(input, 1400)
            val (_, characterSize) = TextGeometry.characterScale(preview)
            val factor = minOf(3.0, max(1.0, 24 / max(characterSize, 3.0)), 2000.0 / preview.sizeLong())
            val probe = if (factor <= 1.05) preview else scope.mat().also {
                Imgproc.resize(preview, it, Size(), factor, factor, Imgproc.INTER_CUBIC)
            }
            val gray = scope.gray(probe)
            val handle = bridge.open(directory.path, osd = false)
            if (handle == 0L) return null
            val scores = try {
                QUARTER_TURNS.map { turn ->
                    job.ensureActive()
                    Mats().use { rotated ->
                        val image = rotated.turn(gray, turn)
                        val words = bridge.words(handle, image.bytes(), image.cols(), image.rows())
                        turn to scoreWords(words?.decodeToString().orEmpty())
                    }
                }.sortedByDescending { it.second.score }
            } finally {
                bridge.close(handle)
            }
            job.ensureActive()
            val (turn, best) = scores.first()
            val runnerUp = scores[1].second
            val margin = (best.score + 1) / (runnerUp.score + 1)
            if (best.tokens >= 5 && best.score >= 12 && margin >= 1.5 &&
                (best.letters >= 12 || best.digits >= 18)
            ) ReadingTurn(turn, DirectionEvidence.Readability) else null
        }

    private data class Evidence(val score: Double, val tokens: Int, val letters: Int, val digits: Int)

    private fun scoreWords(rows: String): Evidence {
        var score = 0.0
        var tokens = 0
        var letters = 0
        var digits = 0
        for (row in rows.lineSequence()) {
            val confidence = row.substringBefore('\t').toDoubleOrNull() ?: continue
            val word = row.substringAfter('\t').trim()
            val text = word.filter(Char::isLetterOrDigit)
            if (confidence < 55 || text.length < 2 || text.length < 0.65 * word.length) continue
            score += minOf(text.length, 12) * (confidence / 100).pow(2)
            tokens++
            letters += text.count(Char::isLetter)
            digits += text.count(Char::isDigit)
        }
        return Evidence(score, tokens, letters, digits)
    }

    private fun dataDirectory(language: String): File? {
        val root = File(context.noBackupFilesDir, "tesseract-4.1.0")
        val data = File(root, "tessdata")
        val name = "$language.traineddata"
        val file = File(data, name)
        return try {
            if (!file.isFile || file.length() == 0L) {
                check(data.isDirectory || data.mkdirs())
                val temporary = File.createTempFile(language, ".tmp", data)
                try {
                    context.assets.open("tessdata/$name").use { input ->
                        temporary.outputStream().use { output -> input.copyTo(output) }
                    }
                    if (!temporary.renameTo(file) && !file.isFile) throw IOException("Cannot initialize OCR data")
                } finally {
                    temporary.delete()
                }
            }
            data
        } catch (_: IOException) {
            null
        } catch (_: IllegalStateException) {
            null
        }
    }

    private companion object {
        val QUARTER_TURNS = listOf(0, 90, 180, 270)
    }
}

@Keep
internal object TesseractBridge {
    init { System.loadLibrary("fixphoto_ocr") }

    external fun open(path: String, osd: Boolean): Long
    external fun close(handle: Long)
    external fun orientation(handle: Long, pixels: ByteArray, width: Int, height: Int): FloatArray?
    external fun words(handle: Long, pixels: ByteArray, width: Int, height: Int): ByteArray?
}
