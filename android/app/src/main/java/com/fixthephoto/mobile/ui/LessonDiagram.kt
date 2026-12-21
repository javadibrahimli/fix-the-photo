package com.fixthephoto.mobile.ui

import androidx.compose.animation.core.*
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.semantics.*
import androidx.compose.ui.unit.dp
import com.fixthephoto.mobile.domain.Step
import kotlin.math.*

/** Coordinate sketches, deliberately separate from the measured image layers. */
@Composable
internal fun LessonDiagram(kind:String,animate:Boolean,title:String,step:Step, durationMs:Int = 1950) {
    var visible by remember { mutableStateOf(false) }
    var replay by remember { mutableIntStateOf(0) }
    val fraction=remember { Animatable(1f) }
    LaunchedEffect(visible,animate,replay) {
        if (visible && animate) {
            fraction.snapTo(0f)
            fraction.animateTo(1f,tween(durationMs,easing=FastOutSlowInEasing))
        } else fraction.snapTo(1f)
    }
    val palette=MaterialTheme.colorScheme
    val accent=palette.primary
    val ink=palette.onSurfaceVariant
    val pop=palette.tertiary
    Canvas(Modifier.fillMaxWidth().height(152.dp).background(palette.surfaceContainerHighest,RoundedCornerShape(16.dp))
        .onGloballyPositioned { visible=it.boundsInWindow().height>it.size.height*.32f }
        .clickable(enabled=animate) { replay++ }.semantics { contentDescription=title }) {
        val t=fraction.value
        val w=size.width
        val h=size.height
        fun p(x:Float,y:Float)=Offset(w*x,h*y)
        val stroke=2.dp.toPx()
        fun line(a:Offset,b:Offset,alpha:Float=1f)=drawLine(accent.copy(alpha),a,b,stroke)
        for(i in 1..19) for(j in 1..9) drawCircle(ink.copy(.14f),1.dp.toPx(),p(i/20f,j/10f))
        when(kind) {
            "warp","quad","crop","support","screen","heat","scale" -> {
                val corners=listOf(p(.23f,.10f),p(.88f,.25f),p(.75f,.91f),p(.12f,.68f))
                val target=listOf(p(.2f,.12f),p(.8f,.12f),p(.8f,.88f),p(.2f,.88f))
                val q=List(4) { i -> when(kind) {
                    "warp" -> corners[i]+(target[i]-corners[i])*t
                    "scale","crop" -> center+(target[i]-center)*(1.3f-.55f*t)
                    "screen" -> target[i]
                    else -> corners[i]
                } }
                if (kind=="screen") {
                    drawRect(ink,p(.15f,.04f),Size(.70f*w,.92f*h))
                    drawRect(palette.surface,p(.2f,.12f),Size(.6f*w,.76f*h))
                }
                for(i in q.indices) {
                    val a=q[i]; val b=q[(i+1)%4]
                    line(a,a+(b-a)*(t*4-i).coerceIn(0f,1f))
                    if(kind=="support") for(j in 1..12) {
                        drawCircle(if(j<=12*t && j!=7) pop else ink.copy(.4f),3.dp.toPx(),a+(b-a)*(j/13f))
                    }
                    if(kind=="heat") for(j in 1..7) drawCircle(pop.copy(.1f),j*4.dp.toPx()*(1.5f-.6f*t),a)
                    drawCircle(pop,4.dp.toPx(),a)
                }
                if(kind=="warp" || kind=="scale") for(i in 1..6) {
                    val u=i/7f
                    line(q[0]+(q[1]-q[0])*u,q[3]+(q[2]-q[3])*u,.55f)
                    line(q[0]+(q[3]-q[0])*u,q[1]+(q[2]-q[1])*u,.55f)
                }
                if(kind=="crop" || kind=="screen") for(i in 0..3)
                    line(p(.32f,.37f+i*.08f),p(.67f-i*.025f,.37f+i*.08f))
            }
            "gaussian" -> {
                // Orthographic projection of the Gaussian weight surface.
                val angle=.28f+t*.74f
                fun project(x:Float,y:Float):Offset {
                    val u=x*cos(angle)-y*sin(angle)
                    val v=x*sin(angle)+y*cos(angle)
                    val z=exp(-.5f*(x*x+y*y))
                    return p(.5f+.116f*u,.61f+.08f*v-.49f*z)
                }
                for(i in -12..12) for(j in -12 until 12) {
                    val x=i*.2f
                    val y=j*.2f
                    line(project(x,y),project(x,y+.2f),.65f)
                    line(project(y,x),project(y+.2f,x),.65f)
                }
                for(i in -2..2) for(j in -2..2) drawCircle(pop,2.5.dp.toPx(),project(i.toFloat(),j.toFloat()))
            }
            "hough" -> {
                for(i in -2..2) {
                    var prev=p(.08f,.5f+i*.14f)
                    for(j in 1..max(1,(120*t).toInt())) {
                        val a=j*PI/120
                        val next=p(.08f+j*.007f,.5f+.14f*(i*cos(a)-sin(a)).toFloat())
                        line(prev,next,.72f); prev=next
                    }
                }
                if (t>.5f) drawCircle(pop,6.dp.toPx(),p(.5f,.36f))
            }
            "texture","glyph" -> {
                for(i in 0..15) for(j in 0..6) {
                    val a=p(.06f+.055f*i,.13f+.11f*j)
                    val b=if (kind=="texture") {
                        if (i in 4..11) .12f else (.32f+.21f*((i+2*j)%4))
                    } else if (i==5 || j==0 && i in 5..11 || j==3 && i in 5..9) 1f else .12f
                    drawRect(accent.copy(b),a,Size(.05f*w,.1f*h))
                }
                drawRect(pop,p(.055f+.71f*t,.105f),Size(.17f*w,.79f*h),style=Stroke(stroke))
            }
            "fit","lines" -> {
                for(j in 0..2) for(i in 0..11) {
                    val x=.09f+i*.072f
                    val y=.26f+j*.26f
                    if(kind=="fit") {
                        val bad=(i+j)%7==0
                        drawCircle(if(bad) pop.copy(1-.72f*t) else ink,3.dp.toPx(),p(x,y-.09f*x+if(bad) .11f else .018f*sin(5f*i)))
                    } else {
                        val height=.07f+(i%3)*.03f
                        drawRect(ink.copy(.6f),p(x,y-height),Size(.042f*w,height*h))
                    }
                    if(i==0) line(p(.07f,y),p(.93f,y-if(kind=="fit") .09f*t else 0f),.2f+.8f*t)
                }
            }
            "rotate","ocr" -> {
                val angle=if(kind=="rotate") step.metric?.toFloat() ?: 0f else 270f
                rotate((t-1)*angle) {
                    val side=h*.7f
                    val a=center-Offset(side*.4f,side*.5f)
                    drawRect(accent,a,Size(side*.8f,side),style=Stroke(stroke))
                    for(i in 1..5) line(a+Offset(side*.12f,side*.15f*i),a+Offset(side*(if(i==5) .42f else .65f),side*.15f*i))
                }
            }
            else -> {
                val bars=if(kind=="votes") listOf(.18f,.36f,.76f,.24f) else listOf(.34f,.65f,.28f,.58f,.76f,.48f)
                bars.forEachIndexed { i,b ->
                    val gap=.8f/bars.size
                    drawRect(if(b==bars.max()) pop else accent.copy(.65f),p(.12f+i*gap,.88f-t*b),Size(w*gap*.74f,h*b*t))
                }
                line(p(.08f,.88f),p(.92f,.88f))
            }
        }
    }
}
