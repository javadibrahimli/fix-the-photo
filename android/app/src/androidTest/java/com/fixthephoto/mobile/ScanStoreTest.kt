package com.fixthephoto.mobile

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Matrix
import android.database.sqlite.SQLiteDatabase
import android.net.Uri
import androidx.room.Room
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.fixthephoto.mobile.data.local.PreferencesStore
import com.fixthephoto.mobile.data.local.ScanDatabase
import com.fixthephoto.mobile.data.local.ScanStore
import com.fixthephoto.mobile.data.local.comparisonMigration
import com.fixthephoto.mobile.data.local.cornersMigration
import com.fixthephoto.mobile.data.local.timingMigration
import com.fixthephoto.mobile.domain.Decision
import com.fixthephoto.mobile.domain.Delivery
import com.fixthephoto.mobile.domain.Preferences
import com.fixthephoto.mobile.domain.OrientationMode
import com.fixthephoto.mobile.domain.RunMode
import com.fixthephoto.mobile.domain.Scan
import com.fixthephoto.mobile.domain.DirectionEvidence
import com.fixthephoto.mobile.domain.ImageVariant
import com.fixthephoto.mobile.domain.ModelAccess
import com.fixthephoto.mobile.domain.PageCorner
import com.fixthephoto.mobile.domain.validPageCorners
import com.fixthephoto.mobile.domain.Stage
import java.io.File
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.json.JSONObject

@RunWith(AndroidJUnit4::class)
class ScanStoreTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun measuredModesSkipPlaybackAndPersistTiming() = runBlocking {
        val fixture = document()
        try {
            withStore { store ->
                for (mode in listOf(RunMode.Fast, RunMode.MathOnly)) {
                    val settings = Preferences(maxSide = 800, runMode = mode, localBackup = true,
                        orientation = if (mode == RunMode.MathOnly) OrientationMode.OcrFirst else OrientationMode.Fusion)
                    val scan = store.process(Uri.fromFile(fixture), settings, null,
                        { error("Input preview") }, { error("Stage event") }, { error("Step playback") })
                    try {
                        assertTrue(requireNotNull(scan.totalNanos) > 0)
                        assertEquals(Stage.entries, scan.steps.map { it.stage })
                        assertTrue(scan.steps.all { requireNotNull(it.durationNanos) >= 0L })
                        assertTrue(scan.steps.sumOf { requireNotNull(it.durationNanos) } <= requireNotNull(scan.totalNanos))
                        assertEquals(mode, scan.runMode)
                        assertEquals(scan, store.get(scan.id))
                        assertEquals(setOf("original.jpg", "color.jpg"), scan.color.parentFile!!.list()!!.toSet())
                        assertTrue(scan.color.length() > 0)
                        if (mode == RunMode.MathOnly) {
                            assertEquals(Decision.Disabled, scan.at(Stage.NeuralCorners).decision)
                            assertEquals(Decision.Skipped, scan.at(Stage.CharacterShape).decision)
                            assertEquals(Decision.Skipped, scan.at(Stage.OcrDirection).decision)
                        }
                    } finally {
                        store.delete(scan.id)
                    }
                }
            }
        } finally {
            fixture.delete()
        }
    }

    @Test fun scanPersistsTheReferenceStagesAndProcessingTimes() = runBlocking {
        val fixture = document()
        withStore { store ->
            val stages = mutableListOf<Stage>()
            val scan = store.process(Uri.fromFile(fixture), Preferences(maxSide = 800), 90, {}, {}, { stages.add(it.stage); delay(120) })
            try {
                assertEquals(Stage.entries, stages)
                assertEquals(Decision.Preview, scan.at(Stage.Corners).decision)
                assertEquals(Decision.Applied, scan.at(Stage.Perspective).decision)
                assertEquals(Decision.Manual, scan.at(Stage.Orientation).decision)
                assertEquals(90.0, scan.at(Stage.Orientation).metric)
                assertTrue(scan.steps.all { (it.durationNanos ?: -1L) >= 0L })
                assertTrue(requireNotNull(scan.at(Stage.OcrDirection).durationNanos) < 120_000_000L)
                assertEquals(scan.steps.sumOf { requireNotNull(it.durationNanos) }, scan.totalNanos)
                assertTrue(scan.steps.all { it.before.isFile && it.after.isFile })
                assertEquals(scan, store.get(scan.id))
                assertEquals(scan.color, scan.steps.last().after)
                assertEquals("jpg", scan.steps.last().after.extension)
                val before = requireNotNull(BitmapFactory.decodeFile(scan.steps.last().before.path))
                val after = requireNotNull(BitmapFactory.decodeFile(scan.color.path))
                try {
                    assertEquals(before.width, after.height)
                    assertEquals(before.height, after.width)
                } finally {
                    before.recycle()
                    after.recycle()
                }
            } finally {
                store.delete(scan.id)
                fixture.delete()
            }
            assertFalse(scan.color.exists())
            assertNull(store.get(scan.id))
        }
        Unit
    }

    @Test fun blankPhotoAbstainsAndRetriesOnlyTheInterruptedImage() = runBlocking {
        val fixture = document(blank = true)
        withStore { store ->
            val scan = store.process(Uri.fromFile(fixture), Preferences(), null, {}, {}, {})
            try {
                assertEquals(Stage.entries, scan.steps.map { it.stage })
                assertEquals(Decision.NoPage, scan.at(Stage.Perspective).decision)
                assertEquals(Decision.UncertainDirection, scan.at(Stage.Orientation).decision)
                assertEquals(scan.original, scan.color)
                val access = ModelAccess("https://example.com/v1", "vision", "test")
                val (raw, processed) = store.startComparison(scan.id, "Başlık nedir?", access)
                assertEquals(ImageVariant.Original, raw.variant)
                assertEquals(ImageVariant.Processed, processed.variant)
                store.updateReply(raw.replyId, "Giriş yanıtı", Delivery.Complete)
                store.updateReply(processed.replyId, "Parça", Delivery.Pending)
                store.recover()
                val failed = store.comparisons(scan.id).first().single()
                assertEquals("Başlık nedir?", failed.question)
                assertEquals(listOf(Delivery.Complete, Delivery.Interrupted), failed.answers.map { it.delivery })
                val retry = store.retryAnswer(scan.id, processed.replyId, access)
                assertEquals(processed, retry)
                store.updateReply(retry.replyId, "İşlenmiş yanıt", Delivery.Complete)
                val answers = store.comparisons(scan.id).first().single().answers
                assertEquals(listOf("Giriş yanıtı", "İşlenmiş yanıt"), answers.map { it.text })
                store.startComparison(scan.id, "Keep this question", access)
                store.deleteComparison(scan.id, failed.id)
                store.updateReply(raw.replyId, "A late chunk", Delivery.Complete)
                val kept = store.comparisons(scan.id).first().single()
                assertEquals("Keep this question", kept.question)
                assertEquals(2, kept.answers.size)
                assertTrue(scan.original.isFile)
            } finally {
                store.delete(scan.id)
                fixture.delete()
            }
            assertTrue(store.comparisons(scan.id).first().isEmpty())
        }
        Unit
    }

    @Test fun nativeOcrCorrectsClockwiseTextUsingMeasuredEvidence() = runBlocking {
        val upright = Bitmap.createBitmap(1150, 770, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(upright)
        canvas.drawColor(Color.WHITE)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.BLACK; textSize = 33f }
        repeat(13) { row ->
            canvas.drawText(
                if (row % 2 == 0) "Quarterly revenue increased across every store." else "Reports compare the demand for printed editions.",
                65f, 94f + row * 49f, paint,
            )
        }
        val turned = Bitmap.createBitmap(upright, 0, 0, upright.width, upright.height, Matrix().apply { postRotate(90f) }, false)
        val file = File.createTempFile("orientation-", ".jpg", context.cacheDir)
        file.outputStream().use { turned.compress(Bitmap.CompressFormat.JPEG, 94, it) }
        upright.recycle()
        turned.recycle()
        try {
            withStore { store ->
                val scan = store.process(Uri.fromFile(file), Preferences(orientation = OrientationMode.OcrFirst), null, {}, {}, {})
                try {
                    val orientation = scan.steps.last()
                    assertEquals(270.0, orientation.metric)
                    assertTrue(orientation.evidence in listOf(DirectionEvidence.Script, DirectionEvidence.Readability))
                } finally {
                    store.delete(scan.id)
                }
            }
        } finally {
            file.delete()
        }
    }

    @Test fun defaultFusionMatchesTheBranchReferencePhoto() = runBlocking {
        val fixture = File.createTempFile("branch-reference-", ".jpg", context.cacheDir)
        try {
            InstrumentationRegistry.getInstrumentation().context.assets.open("docaligner-reference.jpg").use { input ->
                fixture.outputStream().use { input.copyTo(it) }
            }
            withStore { store ->
                val scan = store.process(Uri.fromFile(fixture), Preferences(), null, {}, {}, {})
                try {
                    assertEquals(Decision.Applied, scan.at(Stage.Perspective).decision)
                    assertTrue(requireNotNull(scan.at(Stage.OrientationDecision).metric) >= 60.0)
                    assertEquals(180.0, scan.at(Stage.Orientation).metric)
                    assertEquals(DirectionEvidence.Classical, scan.at(Stage.Orientation).evidence)
                } finally {
                    store.delete(scan.id)
                }
            }
        } finally {
            fixture.delete()
        }
    }

    @Test fun migrationRetainsExistingScansAndProcessedAnswers() = runBlocking {
        val name = "upgrade-test-${System.nanoTime()}.db"
        val file = context.getDatabasePath(name)
        file.parentFile?.mkdirs()
        val schema = InstrumentationRegistry.getInstrumentation().context.assets
            .open("com.fixthephoto.mobile.data.local.ScanDatabase/1.json")
            .bufferedReader().use { JSONObject(it.readText()).getJSONObject("database") }
        SQLiteDatabase.openOrCreateDatabase(file, null).use { old ->
            val entities = schema.getJSONArray("entities")
            repeat(entities.length()) { index ->
                val entity = entities.getJSONObject(index)
                val table = entity.getString("tableName")
                old.execSQL(entity.getString("createSql").replace("\${TABLE_NAME}", table))
                entity.optJSONArray("indices")?.let { indices ->
                    repeat(indices.length()) { i ->
                        old.execSQL(indices.getJSONObject(i).getString("createSql").replace("\${TABLE_NAME}", table))
                    }
                }
            }
            val queries = schema.getJSONArray("setupQueries")
            repeat(queries.length()) { old.execSQL(queries.getString(it)) }
            old.execSQL("INSERT INTO scans VALUES ('old', 1, 'Full', 'original.jpg', 'color.jpg')")
            old.execSQL("INSERT INTO messages VALUES (1, 'old', 'User', 'Original question', 'Complete')")
            old.execSQL("INSERT INTO messages VALUES (2, 'old', 'Assistant', 'Saved answer', 'Complete')")
            old.execSQL("INSERT INTO messages VALUES (3, 'old', 'User', 'Keep the next question', 'Complete')")
            old.execSQL("INSERT INTO messages VALUES (4, 'old', 'Assistant', 'Keep the next answer', 'Complete')")
            old.version = 1
        }
        val database = Room.databaseBuilder(context, ScanDatabase::class.java, name).addMigrations(comparisonMigration, cornersMigration, timingMigration).build()
        try {
            val repository = ScanStore(context, database)
            assertTrue(repository.get("old")?.legacy == true)
            assertNull(repository.get("old")?.totalNanos)
            val previous = repository.comparisons("old").first().first()
            assertEquals("Original question", previous.question)
            assertEquals("Saved answer", previous.answers.single().text)
            assertEquals(ImageVariant.Processed, previous.answers.single().variant)
            repository.deleteComparison("old", previous.id)
            val kept = repository.comparisons("old").first().single()
            assertEquals("Keep the next question", kept.question)
            assertEquals("Keep the next answer", kept.answers.single().text)
        } finally {
            database.close()
            context.deleteDatabase(name)
        }
    }

    @Test fun changingProvidersIsolatesKeysAndRestoresThePreviousKey() = runBlocking {
        val prefs = PreferencesStore(context)
        val original = prefs.settings.value
        val backup = if (original.hasKey && original.model.isNotBlank()) prefs.modelAccess().key else null
        try {
            prefs.saveModel("https://first.example/v1", "vision", "test-key", false)
            assertEquals("test-key", prefs.modelAccess().key)
            prefs.saveModel("https://first.example/v1/chat/completions/", "vision", null, false)
            assertTrue(prefs.settings.value.hasKey)
            prefs.saveModel("https://second.example/v1", "vision", null, false)
            assertFalse(prefs.settings.value.hasKey)
            prefs.saveModel("https://second.example/v1", "vision", "other-test-key", false)
            assertEquals("other-test-key", prefs.modelAccess().key)
            prefs.saveModel("https://first.example/v1", "vision", null, false)
            assertEquals("test-key", prefs.modelAccess().key)
        } finally {
            prefs.saveModel("https://first.example/v1", "vision", null, true)
            prefs.saveModel("https://second.example/v1", "vision", null, true)
            prefs.saveModel(original.endpoint, original.model, backup, backup == null)
        }
    }

    @Test fun manualCornersUseTheOriginalAndPersistTheExactSelection() = runBlocking {
        val selected = listOf(PageCorner(0.13, 0.2), PageCorner(0.84, 0.17), PageCorner(0.88, 0.79), PageCorner(0.11, 0.82))
        assertTrue(validPageCorners(selected))
        assertFalse(validPageCorners(listOf(selected[0], selected[2], selected[1], selected[3])))
        val fixture = document(blank = true)
        withStore { store ->
            val scan = store.process(Uri.fromFile(fixture), Preferences(), 0, {}, {}, {}, manualCorners = selected)
            try {
                assertEquals(Decision.Manual, scan.at(Stage.Corners).decision)
                assertEquals(Decision.Applied, scan.at(Stage.Perspective).decision)
                assertEquals(selected, store.get(scan.id)?.at(Stage.Corners)?.corners)
                val dimensions = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                BitmapFactory.decodeFile(scan.color.path, dimensions)
                assertTrue(dimensions.outWidth in 630..710)
                assertTrue(dimensions.outHeight in 390..430)
            } finally {
                store.delete(scan.id)
                fixture.delete()
            }
        }
        Unit
    }

    @Test fun offlineSamplesRetainAllCornersAndTextDirection() = runBlocking {
        withStore { store ->
            val fixtures = listOf(
                "sample_perspective.jpg" to listOf(373,63,1044,207,946,1112,88,919),
                "sample_texture.jpg" to listOf(204,99,961,69,1022,1056,175,1098),
                "sample_turn.jpg" to listOf(154,75,982,105,1056,1071,101,1102),
                "sample_screen.jpg" to listOf(427,333,788,357,760,831,395,801)
            )
            for ((id,points) in fixtures) {
                val input = File(context.cacheDir,id)
                InstrumentationRegistry.getInstrumentation().context.assets.open("fixtures/$id").use { src ->
                    input.outputStream().use { src.copyTo(it) }
                }
                val scan = try { store.process(Uri.fromFile(input), Preferences(), null, {}, {}, {}) }
                    finally { input.delete() }
                try {
                    assertEquals(Stage.entries,scan.steps.map { it.stage })
                    assertEquals(Decision.Applied,scan.at(Stage.Perspective).decision)
                    if (id=="sample_screen.jpg") assertEquals(Decision.Applied,scan.at(Stage.ScreenRecovery).decision)
                    val q=scan.at(Stage.CornerRefinement).corners
                    assertEquals(4,q.size)
                    for (j in 0..3) assertTrue("fixture $id, corner $j: ${q[j]}",kotlin.math.hypot(q[j].x*1199-points[2*j],q[j].y*1199-points[2*j+1])<10)
                    assertEquals(if(id=="sample_turn.jpg") 180.0 else 0.0,scan.at(Stage.Orientation).metric)
                    assertTrue(File(scan.original.parentFile,"lab-edges.jpg").isFile)
                    assertTrue(File(scan.original.parentFile,"lab.json").isFile)
                } finally { store.delete(scan.id) }
            }
        }
    }

    @Test fun rotationGalleryUsesTheSameDecisionsInBothModes() = runBlocking {
        val examples = listOf(
            R.drawable.wilddoc_tablevqa_vwtq_1_1416 to 270,
            R.drawable.wilddoc_chartqa_test_augmented_4_2261 to 90,
            R.drawable.wilddoc_chartqa_test_augmented_1_1424 to 180,
            R.drawable.wilddoc_tablevqa_fintabnetqa_2_122 to 180,
        )
        withStore { store ->
            for ((image, expected) in examples) {
                val uri = Uri.parse("android.resource://${context.packageName}/$image")
                var reference: List<Decision>? = null
                for (mode in listOf(RunMode.Lesson, RunMode.Fast)) {
                    val result = store.process(uri, Preferences(runMode = mode), null, {}, {}, {})
                    try {
                        assertEquals(expected.toDouble(), result.at(Stage.Orientation).metric)
                        assertEquals(Stage.entries, result.steps.map { it.stage })
                        assertTrue(result.steps.all { requireNotNull(it.durationNanos) >= 0L })
                        val decisions = result.steps.map { it.decision }
                        if (reference != null) assertEquals(reference, decisions)
                        reference = decisions
                    } finally {
                        store.delete(result.id)
                    }
                }
            }
        }
    }

    @Test fun wildDocPhotosMatchOriginalFilesAndReferenceGeometry() = runBlocking {
        data class Fixture(val image:Int, val turn:Int, val hash:String, val xy:List<Double>)
        val photos = listOf(
            Fixture(R.drawable.wilddoc_tablevqa_vwtq_1_1416, 270,
                "a998a65850a749f6472914d24cb3cabbe11043ca66870c29074db535e476b0c3",
                listOf(0.05070, 0.03031, 0.99935, 0.00030, 0.86664, 0.95772, 0.10945, 0.96270)),
            Fixture(R.drawable.wilddoc_chartqa_test_augmented_1_1422, 0,
                "bfd47706f50693b7f6de07621740820ba97d551c4902f23ab5c9ef431c5833c0",
                listOf(0.11223, 0.13503, 0.82974, 0.13364, 0.94079, 0.82632, 0.06518, 0.87970)),
            Fixture(R.drawable.wilddoc_chartqa_test_augmented_1_1424, 180,
                "bf3fe67e9389ea2fb02bca2473f538e5fb25dde7d8b7c69c26aba0e7f3194676",
                listOf(0.09820, 0.05549, 0.91486, 0.08929, 0.80977, 0.87149, 0.18327, 0.94451)),
            Fixture(R.drawable.wilddoc_tablevqa_vwtq_2_1102, 0,
                "94bc49cb97fdf0491dda677601c6b655b0617bcb4b0ff9646e180d0fb85e6e27",
                listOf(0.06817, 0.04165, 0.91300, 0.08915, 0.96617, 0.94388, 0.04919, 0.85770))
        )
        withStore { store ->
            for ((image,turn,hash,xy) in photos) {
                val name=context.resources.getResourceEntryName(image)
                val bytes=context.resources.openRawResource(image).use { it.readBytes() }
                val digest=java.security.MessageDigest.getInstance("SHA-256").digest(bytes)
                assertEquals(name,hash,digest.joinToString("") { "%02x".format(it) })
                val uri=Uri.parse("android.resource://${context.packageName}/$image")
                val result=store.process(uri,Preferences(),null,{},{},{})
                try {
                    assertEquals(Stage.entries,result.steps.map { it.stage })
                    assertEquals(name,Decision.Applied,result.at(Stage.Perspective).decision)
                    assertEquals(name,turn.toDouble(),result.at(Stage.Orientation).metric)
                    val q=result.at(Stage.CornerRefinement).corners
                    assertEquals(4,q.size)
                    q.forEachIndexed { j,c ->
                        assertTrue("$name corner $j: $c",kotlin.math.hypot(c.x-xy[2*j],c.y-xy[2*j+1])<.035)
                    }
                    if (InstrumentationRegistry.getArguments().getString("preview")=="yes")
                        result.color.copyTo(File(context.cacheDir,"$name.jpg"),overwrite=true)
                } finally { store.delete(result.id) }
            }
        }
    }

    private fun Scan.at(stage: Stage) = steps.single { it.stage == stage }

    private suspend fun withStore(test: suspend (ScanStore) -> Unit) {
        val database = Room.inMemoryDatabaseBuilder(context, ScanDatabase::class.java).build()
        try {
            test(ScanStore(context, database))
        } finally {
            database.close()
        }
    }

    private fun document(blank: Boolean = false): File {
        val bitmap = Bitmap.createBitmap(900, 650, Bitmap.Config.ARGB_8888)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        val canvas = Canvas(bitmap)
        canvas.drawColor(if (blank) Color.WHITE else Color.rgb(35, 55, 69))
        if (!blank) {
            val sheet = Path().apply {
                moveTo(113f, 84f)
                lineTo(770f, 113f)
                lineTo(790f, 569f)
                lineTo(103f, 587f)
                close()
            }
            paint.color = Color.rgb(250, 246, 238)
            canvas.drawPath(sheet, paint)
            paint.color = Color.rgb(35, 36, 38)
            paint.textSize = 32f
            repeat(7) { row -> canvas.drawText("Q${row + 1}  Revenue grows 12.5%", 160f, 170f + row * 52f, paint) }
            paint.color = Color.rgb(20, 120, 140)
            repeat(5) { column ->
                val x = 602f + column * 27f
                canvas.drawRect(x, 490f - (35 + column * 34), x + 18f, 490f, paint)
            }
        }
        val file = File.createTempFile("integration-doc-", ".jpg", context.cacheDir)
        file.outputStream().use { bitmap.compress(Bitmap.CompressFormat.JPEG, 93, it) }
        bitmap.recycle()
        return file
    }
}
