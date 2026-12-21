package com.fixthephoto.mobile.data.scan

import ai.onnxruntime.*
import android.content.Context

import java.nio.FloatBuffer
import kotlin.math.roundToInt
import org.opencv.core.*
import org.opencv.imgproc.Imgproc

/** Port of main 2326c90, orientation/document.py. Class labels are input turns. */
internal class DocumentVote(context: Context) {
    private val env by lazy { OrtEnvironment.getEnvironment() }
    private val net by lazy {
        val bytes = context.assets.open("orientation/doc.onnx").use { it.readBytes() }
        OrtSession.SessionOptions().use {
            it.setIntraOpNumThreads(1)
            env.createSession(bytes, it)
        }
    }
    private fun classify(crops: List<Mat>): List<FloatArray> {
        val mean = floatArrayOf(.485f,.456f,.406f)
        val std = floatArrayOf(.229f,.224f,.225f)
        val plane = 224*224
        val batch = FloatArray(crops.size*3*plane)
        crops.forEachIndexed { i, crop ->
            val bytes = crop.bytes()
            for (c in 0..2) for (j in 0 until plane)
                batch[(i*3+c)*plane+j] = (bytes[3*j+2-c].unsigned()/255f-mean[c])/std[c]
        }
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(batch), longArrayOf(crops.size.toLong(),3,224,224)).use { tensor ->
            net.run(mapOf(net.inputNames.first() to tensor)).use { out ->
                val buf = (out[0] as OnnxTensor).floatBuffer
                List(crops.size) { FloatArray(4).also { buf.get(it) } }
            }
        }
    }
    fun detect(input: Mat): RotationConsensus.Vote? = Mats().use { scope ->
        with(scope) {
            val w = input.cols()
            val h = input.rows()
            val d = minOf(w,h)
            fun square(image: Mat) = mat().also { Imgproc.resize(image,it,Size(224.0,224.0)) }
            val s = maxOf(1,(.35*d).roundToInt())
            // A uniform camera frame has no meaningful reading direction.
            val full = square(input)
            val range = Core.minMaxLoc(gray(full))
            if (range.maxVal - range.minVal < 12) return null
            val scale = 256.0/d
            val base = if (input.sizeLong()*scale > 2048) own(input.submat(Rect((w-d)/2,(h-d)/2,d,d))) else input
            val large = mat()
            Imgproc.resize(base,large,Size(),scale,scale)
            val center = own(large.submat(Rect((large.cols()-224)/2,(large.rows()-224)/2,224,224)))
            val scores = classify(listOf(center, full).flatMap { view ->
                List(4) { turn(view, (360 - 90 * it) % 360) }
            })
            RotationConsensus.decide(scores) {
                val tiles = List(9) {
                    square(own(input.submat(Rect(it%3*(w-s)/2,it/3*(h-s)/2,s,s))))
                }
                classify(tiles + tiles.map { turn(it, 180) })
            }
        }
    }
}
