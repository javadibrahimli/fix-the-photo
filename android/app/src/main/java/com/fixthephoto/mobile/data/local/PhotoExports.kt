package com.fixthephoto.mobile.data.local

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import androidx.core.content.FileProvider
import java.io.File
import java.io.IOException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext

internal class PhotoExports(private val context: Context) {
    suspend fun share(file: File): Uri = withContext(Dispatchers.IO) {
        val directory = File(context.cacheDir, "exports").apply { mkdirs() }
        val now = System.currentTimeMillis()
        directory.listFiles()?.filter { now - it.lastModified() > 24 * 60 * 60 * 1000L }?.forEach { it.delete() }
        val copy = File.createTempFile("fixphoto-", ".jpg", directory)
        try {
            file.copyTo(copy, overwrite = true)
            FileProvider.getUriForFile(context, "${context.packageName}.files", copy)
        } catch (e: Exception) {
            copy.delete()
            throw e
        }
    }

    suspend fun save(file: File): Unit = withContext(Dispatchers.IO + NonCancellable) {
        val resolver = context.contentResolver
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, "FixPhoto_${System.currentTimeMillis()}.jpg")
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/FixPhoto")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: throw IOException("MediaStore insert failed")
        try {
            val stream = resolver.openOutputStream(uri) ?: throw IOException("MediaStore stream unavailable")
            stream.use { output -> file.inputStream().use { it.copyTo(output) } }
            val finished = ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }
            if (resolver.update(uri, finished, null, null) != 1) throw IOException("MediaStore publish failed")
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            throw e
        }
    }
}
