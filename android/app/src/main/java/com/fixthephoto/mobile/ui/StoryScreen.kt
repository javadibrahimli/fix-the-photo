package com.fixthephoto.mobile.ui

import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.*
import androidx.compose.foundation.*
import androidx.compose.foundation.gestures.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.*
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import com.fixthephoto.mobile.R
import com.fixthephoto.mobile.domain.*
import java.io.File
import kotlin.math.*
import kotlinx.coroutines.*
import org.json.JSONObject

@Composable
internal fun SampleGallery(open: (Int) -> Unit) {
    val examples = listOf(
        Triple(R.drawable.wilddoc_tablevqa_vwtq_1_1416, R.string.sample_a, "TableVQA-vwtq-1-1416.jpg"),
        Triple(R.drawable.wilddoc_chartqa_test_augmented_4_2261, R.string.sample_b, "ChartQA-test_augmented-4-2261.jpg"),
        Triple(R.drawable.wilddoc_chartqa_test_augmented_1_1424, R.string.sample_c, "ChartQA-test_augmented-1-1424.jpg"),
        Triple(R.drawable.wilddoc_tablevqa_fintabnetqa_2_122, R.string.sample_d, "TableVQA-fintabnetqa-2-122.jpg")
    )
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text(stringResource(R.string.samples), Modifier.semantics { heading() }, style=MaterialTheme.typography.titleLarge)
        Text(stringResource(R.string.sample_hint),style=MaterialTheme.typography.bodySmall)
        for (pair in examples.chunked(2)) Row(horizontalArrangement=Arrangement.spacedBy(10.dp)) {
            for ((image,label,filename) in pair) Surface({ open(image) },Modifier.weight(1f), shape=RoundedCornerShape(18.dp),
                color=MaterialTheme.colorScheme.surfaceContainer) {
                Column {
                    AsyncImage(image,null,Modifier.fillMaxWidth().aspectRatio(1.2f),contentScale=ContentScale.Fit)
                    Column(Modifier.padding(10.dp),verticalArrangement=Arrangement.spacedBy(3.dp)) {
                        Text(stringResource(label),style=MaterialTheme.typography.titleSmall)
                        Text(filename,style=MaterialTheme.typography.labelSmall,color=MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                }
            }
        }
    }
}

private data class Lesson(val formula:String,val diagram:String,val metric:String,val legend:String,val effect:String)
private data class Lab(val lessons:Map<Stage,Lesson>,val stats:JSONObject,val images:Map<String,File>,val notes:Map<String,String>)

@Composable
internal fun StoryScreen(scan:Scan, detail:(Int)->Unit) {
    val context=LocalContext.current
    val lang=if (LocalConfiguration.current.locales[0].language=="tr") "tr" else "en"
    val lab by produceState<Lab?>(null,scan.id,lang) {
        value=withContext(Dispatchers.IO) {
            val catalog=context.assets.open("education/steps.json").bufferedReader().use { JSONObject(it.readText()) }
            val dir=scan.original.parentFile
            val stats=runCatching { JSONObject(File(dir,"lab.json").readText()) }.getOrDefault(JSONObject())
            val lessons=Stage.entries.associateWith { stage ->
                val row=catalog.getJSONObject(stage.name)
                val words=row.getJSONArray(lang)
                Lesson(row.getString("formula"),row.getString("diagram"),row.getString("metric"),words.getString(0),words.getString(1))
            }
            val images=listOf("gray","blur","edges","first","close","distance","paper","laws")
                .associateWith { File(dir,"lab-$it.jpg") }.filterValues { it.exists() }
            val notes=context.assets.open("education/analysis.json").bufferedReader().use { JSONObject(it.readText()) }
            Lab(lessons,stats,images,images.keys.filter { it!="first" }.associateWith { notes.getJSONObject(it).getString(lang) })
        }
    }
    val data=lab ?: return Box(Modifier.fillMaxSize(),contentAlignment=Alignment.Center) { CircularProgressIndicator() }
    val list=rememberLazyListState()
    val strip=rememberLazyListState()
    val scope=rememberCoroutineScope()
    val active by remember { derivedStateOf {
        val info=list.layoutInfo
        info.visibleItemsInfo.maxByOrNull {
            min(it.offset+it.size,info.viewportEndOffset)-max(it.offset,info.viewportStartOffset)
        }?.index ?: 0
    } }
    var reduced by rememberSaveable { mutableStateOf(false) }
    LaunchedEffect(active) {
        if (reduced) strip.scrollToItem(active) else strip.animateScrollToItem(active)
    }
    Column(Modifier.fillMaxSize().padding(horizontal=14.dp)) {
        Row(verticalAlignment=Alignment.CenterVertically) {
            Text(stringResource(R.string.processing_count,active+1,scan.steps.size),
                Modifier.weight(1f),style=MaterialTheme.typography.labelLarge,color=MaterialTheme.colorScheme.primary)
            Text(stringResource(R.string.lab_motion),style=MaterialTheme.typography.labelMedium)
            Switch(reduced,{reduced=it},Modifier.padding(start=6.dp).semantics { contentDescription=context.getString(R.string.lab_motion) })
        }
        LazyRow(state=strip,horizontalArrangement=Arrangement.spacedBy(6.dp)) {
            itemsIndexed(scan.steps) { i,step ->
                FilterChip(selected=i==active,onClick={scope.launch { list.scrollToItem(i) }},
                    label={Text("${i+1}  ${stringResource(step.stage.titleRes)}")},modifier=Modifier.heightIn(min=48.dp))
            }
        }
        LinearProgressIndicator(progress={ (active+1f)/scan.steps.size },modifier=Modifier.fillMaxWidth().padding(vertical=6.dp))
        LazyColumn(Modifier.weight(1f),state=list,verticalArrangement=Arrangement.spacedBy(18.dp),
            contentPadding=PaddingValues(vertical=10.dp)) {
            itemsIndexed(scan.steps,key={i,_->i}) { i,step ->
                val reveal=remember { Animatable(0f) }
                LaunchedEffect(active==i,reduced) {
                    if (reduced) reveal.snapTo(1f)
                    else if (active==i) reveal.animateTo(1f,tween(380))
                }
                Surface(Modifier.fillMaxWidth().graphicsLayer {
                    alpha=.78f+.22f*reveal.value
                    translationY=(1-reveal.value)*12.dp.toPx()
                },shape=RoundedCornerShape(24.dp),color=MaterialTheme.colorScheme.surfaceContainerLow) {
                    StepExplainer(scan,i,step,data,active==i,reduced) { detail(i) }
                }
            }
        }
    }
}

@Composable
private fun StepExplainer(scan:Scan,index:Int,step:Step,lab:Lab,active:Boolean,reduced:Boolean,detail:()->Unit) {
    val stage=step.stage
    val notes = stage == Stage.OrientationDecision && lab.stats.optBoolean("handwriting")
    val lesson = if (notes) Lesson("P(k)", "votes", "none",
        stringResource(R.string.handwriting_formula), stringResource(R.string.handwriting_effect))
        else lab.lessons.getValue(stage)
    val equation = if (notes) "Handwriting" else stage.name
    val palette=MaterialTheme.colorScheme
    val title=stringResource(stage.titleRes)
    val stats=lab.stats
    Column(Modifier.padding(16.dp),verticalArrangement=Arrangement.spacedBy(12.dp)) {
        Text(stringResource(R.string.processing_count,index+1,scan.steps.size),style=MaterialTheme.typography.labelLarge,color=palette.primary)
        Text(title,Modifier.semantics { heading() },style=MaterialTheme.typography.headlineSmall)
        Text(stringResource(if (notes) R.string.handwriting_effect else stage.descriptionRes))
        if (index==0 && !stats.has("revision")) InfoPanel(stringResource(R.string.lab_old))
        CompareStep(scan,step,reduced)
        StepDecision(step)
        OutlinedButton(detail,Modifier.fillMaxWidth().heightIn(min=48.dp)) { Text(stringResource(R.string.lab_details)) }
        Surface(shape=RoundedCornerShape(16.dp),color=palette.surfaceContainerHigh) {
            Column(Modifier.fillMaxWidth().padding(14.dp),verticalArrangement=Arrangement.spacedBy(10.dp)) {
                var expanded by rememberSaveable(stage) { mutableStateOf(false) }
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(R.string.lab_math), Modifier.weight(1f),
                        style=MaterialTheme.typography.titleMedium, color=palette.primary)
                    TextButton({ expanded = true }) { Text(stringResource(R.string.formula_zoom)) }
                }
                if (expanded) {
                    androidx.compose.ui.window.Dialog(onDismissRequest = { expanded = false }) {
                        Surface(shape = cardShape, color = palette.surface) {
                            Column(Modifier.verticalScroll(rememberScrollState()).padding(18.dp),
                                verticalArrangement = Arrangement.spacedBy(14.dp)) {
                                Text(title, style = MaterialTheme.typography.titleLarge)
                                Box(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState())) {
                                    AsyncImage("file:///android_asset/education/$equation.png", lesson.formula,
                                        Modifier.width(if (stage == Stage.Perspective || stage == Stage.Orientation) 690.dp else 440.dp).height(142.dp),
                                        contentScale = ContentScale.Fit,
                                        colorFilter = ColorFilter.tint(palette.onSurface))
                                }
                                Text(lesson.legend)
                                Text(lesson.effect, style = MaterialTheme.typography.bodyMedium)
                                TextButton({ expanded = false }, Modifier.align(Alignment.End)) {
                                    Text(stringResource(R.string.formula_close))
                                }
                            }
                        }
                    }
                }
                AsyncImage("file:///android_asset/education/$equation.png",lesson.formula,
                    Modifier.fillMaxWidth().height(90.dp).padding(vertical=6.dp),contentScale=ContentScale.Fit,colorFilter=ColorFilter.tint(palette.onSurface))
                Text(lesson.legend,style=MaterialTheme.typography.bodyMedium)
            }
        }
        Text(stringResource(R.string.lab_figure),style=MaterialTheme.typography.titleSmall)
        LessonDiagram(lesson.diagram,active && !reduced,title,step)
        if (stage==Stage.Corners || stage==Stage.TextureRecovery) AnalysisImages(lab,step,active && !reduced)
        Text(stringResource(R.string.lab_effect),style=MaterialTheme.typography.titleMedium,color=palette.primary)
        Text(lesson.effect)
        Measurements(scan,index,stats,lesson.metric)
        if (stage==Stage.OrientationDecision && stats.has("recheck")) {
            for (angle in listOf(0,90,180,270)) if (stats.has("p$angle")) {
                val value=stats.getDouble("p$angle")
                Row(verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(8.dp)) {
                    Text("$angle°",Modifier.widthIn(min=40.dp),style=MaterialTheme.typography.labelLarge)
                    LinearProgressIndicator(progress={value.toFloat()},modifier=Modifier.weight(1f))
                    Text(stringResource(R.string.metric_percent,value*100),style=MaterialTheme.typography.labelLarge)
                }
            }
            Text(stringResource(R.string.lab_score_hint)+"  ·  "+stringResource(R.string.metric_percent,stats.optDouble("glyphScore", step.metric ?: 0.0)))
            if (stats.optBoolean("recheck")) Text(stringResource(R.string.lab_recheck))
        }
        if (stage == Stage.OrientationDecision && stats.has("voteTime")) {
                val degrees=stats.optInt("vote")
                val vote=if(degrees<0) stringResource(R.string.lab_no_vote) else "$degrees°"
                InfoPanel("PP-LCNet  ·  $vote  ·  "+duration(stats.getLong("voteTime")))
        }
    }
}

@Composable
private fun CompareStep(scan:Scan,step:Step,reduced:Boolean) {
    var total by rememberSaveable { mutableStateOf(false) }
    var overlay by rememberSaveable { mutableStateOf(true) }
    val geometry=scan.steps.firstOrNull { it.stage==Stage.Perspective }?.after ?: scan.original
    val physical=when {
        step.stage<Stage.Perspective -> scan.original
        step.stage==Stage.Orientation -> scan.color
        else -> geometry
    }
    val analysis=step.after!=physical && step.stage!=Stage.Orientation
    Row(horizontalArrangement=Arrangement.spacedBy(8.dp)) {
        FilterChip(!total,{total=false;overlay=true},{Text(stringResource(R.string.one_step))})
        FilterChip(total,{total=true;overlay=false},{Text(stringResource(R.string.cumulative))})
    }
    if (analysis) {
        Row(verticalAlignment=Alignment.CenterVertically) {
            val label=stringResource(R.string.lab_raw)
            Text(label,Modifier.weight(1f))
            Switch(overlay,{overlay=it},Modifier.semantics { contentDescription=label })
        }
        Text(stringResource(R.string.lab_overlay),style=MaterialTheme.typography.bodySmall)
    }
    val left=if (total) scan.original else if(analysis && !overlay) physical else step.before
    val right=if (overlay) step.after else physical
    val frame=Modifier.fillMaxWidth().aspectRatio(1.16f)
    Crossfade(left to right,animationSpec=tween(if(reduced) 0 else 240),label="comparison") { (a,b) ->
        if(a==b) Photo(b,stringResource(step.stage.titleRes),frame)
        else ComparisonSlider(a,b,frame)
    }
    if (physical==scan.original || step.stage>Stage.Perspective && step.stage<Stage.Orientation ||
        step.stage==Stage.Orientation && step.before==step.after)
        Text(stringResource(R.string.lab_unchanged),style=MaterialTheme.typography.bodySmall,color=MaterialTheme.colorScheme.onSurfaceVariant)
}

@Composable
private fun ComparisonSlider(a:File,b:File,frame:Modifier) {
    var fraction by rememberSaveable { mutableFloatStateOf(.5f) }
    var width by remember { mutableIntStateOf(1) }
    val color=MaterialTheme.colorScheme.primary
    val label=stringResource(R.string.lab_slider)
    Column {
        Box(frame.onSizeChanged { width=max(1,it.width) }.draggable(rememberDraggableState {
            fraction=(fraction+it/width).coerceIn(0f,1f)
        },Orientation.Horizontal)) {
            Photo(a,stringResource(R.string.before),Modifier.matchParentSize())
            Photo(b,stringResource(R.string.after),Modifier.matchParentSize().drawWithContent {
                val x=size.width*fraction
                clipRect(left=x) { this@drawWithContent.drawContent() }
                drawLine(color,Offset(x,0f),Offset(x,size.height),3.dp.toPx())
                drawCircle(color,8.dp.toPx(),Offset(x,size.height*.5f))
            })
        }
        Row(Modifier.fillMaxWidth(),horizontalArrangement=Arrangement.SpaceBetween) {
            Text(stringResource(R.string.before),style=MaterialTheme.typography.labelMedium)
            Text(stringResource(R.string.after),style=MaterialTheme.typography.labelMedium)
        }
        Slider(fraction,{fraction=it},Modifier.semantics { contentDescription=label })
    }
}

@Composable
private fun Measurements(scan:Scan,index:Int,stats:JSONObject,metric:String) {
    val step=scan.steps[index]
    val q=step.corners
    val size=stats.optString("size").removeSuffix(" px").split(" × ").mapNotNull { it.toDoubleOrNull() }
    fun fmt(x:Double)="%.2f".format(x)
    @Composable fun show(id:Int,value:String) {
        InfoPanel(stringResource(id)+"  ·  "+value)
    }
    if (metric=="dimensions" && stats.has("size")) show(R.string.lab_input,stats.optString("input")+" → "+stats.optString("size"))
    if (metric=="score" && stats.has("density")) {
        show(R.string.lab_density,fmt(stats.getDouble("density"))+"%")
        if (stats.has("score")) show(R.string.lab_score,fmt(stats.getDouble("score")))
    }
    if (q.size==4 && step.decision !in listOf(Decision.Skipped,Decision.Disabled,Decision.NoEvidence,Decision.Unavailable)) {
        val area=abs(q.indices.sumOf { j -> val a=q[j]; val b=q[(j+1)%4]; a.x*b.y-a.y*b.x })*50
        show(R.string.lab_area,fmt(area)+"%")
        val prior=scan.steps.getOrNull(index-1)?.corners.orEmpty()
        if (metric=="shift" && prior.size==4 && size.size==2)
            show(R.string.lab_distance,fmt(q.zip(prior).map { (a,b)->hypot((a.x-b.x)*(size[0]-1),(a.y-b.y)*(size[1]-1)) }.average())+" px")
    }
    if (metric=="angles" && stats.has("output")) {
        show(R.string.lab_output,stats.getString("output"))
        val corners=scan.steps.getOrNull(index-1)?.corners.orEmpty()
        if (step.decision in listOf(Decision.Applied,Decision.A4) && corners.size==4 && size.size==2) {
            val error=corners.indices.map { j ->
                val p=corners[j]
                fun delta(k:Int)=corners[(j+k)%4].let { (it.x-p.x)*(size[0]-1) to (it.y-p.y)*(size[1]-1) }
                val (x,y)=delta(1)
                val (u,v)=delta(3)
                abs(90-Math.toDegrees(acos(((x*u+y*v)/max(1e-9,hypot(x,y)*hypot(u,v))).coerceIn(-1.0,1.0))))
            }.average()
            show(R.string.lab_angles,fmt(error)+"° → 0° (H)")
        }
    }
}

@Composable
private fun AnalysisImages(lab:Lab,step:Step,animate:Boolean) {
    val stage=step.stage
    val ids=mapOf("gray" to R.string.lab_gray,"blur" to R.string.lab_blur,"close" to R.string.lab_close,
        "distance" to R.string.lab_dist,"paper" to R.string.lab_paper)
    val options=lab.images.keys.filter { it!="first" && (it=="laws") == (stage==Stage.TextureRecovery) }
    if(options.isEmpty()) return
    var open by rememberSaveable { mutableStateOf(false) }
    var current by rememberSaveable { mutableStateOf(options.first()) }
    OutlinedButton({open=!open},Modifier.fillMaxWidth()) { Text(stringResource(R.string.lab_images)+if(open) "  −" else "  +") }
    if (!open) return
    LazyRow(horizontalArrangement=Arrangement.spacedBy(6.dp)) {
        items(options) { key ->
            FilterChip(key==current,{current=key},{ Text(ids[key]?.let { stringResource(it) } ?: if(key=="edges") "Canny" else "Laws") })
        }
    }
    val before=when(current) {
        "blur","paper" -> lab.images["gray"]
        "edges" -> lab.images["blur"]
        "distance" -> lab.images["edges"]
        "close" -> lab.images["first"]
        else -> null
    } ?: step.before
    val frame=Modifier.fillMaxWidth().aspectRatio(1f)
    key(current) { ComparisonSlider(before,lab.images.getValue(current),frame) }
    Text(lab.notes.getValue(current),style=MaterialTheme.typography.bodyMedium)
    if(current=="blur") LessonDiagram("gaussian",animate,stringResource(R.string.lab_blur),step)
    Text(when(current) {
        "gray" -> "Y = 0.299 R + 0.587 G + 0.114 B"
        "blur" -> "G(x,y) = exp(−(x²+y²)/2σ²) / (2πσ²)   •   5 × 5, σ = 1"
        "edges" -> "‖∇I‖ = √(Gₓ² + Gᵧ²)   •   25/75 ∪ 50/150 ∪ 90/220"
        "close" -> "(E ⊕ K) ⊖ K   •   5 × 5   •   Canny 25/75"
        "distance" -> "D(p) = min ‖p − q‖₂ , q ∈ E"
        "paper" -> "Y > max(65, 0.9 × Otsu)  ∧  S < 65   •   HSV"
        else -> "E5E5  ·  S5S5  ·  R5R5  ·  E5S5  ·  S5E5"
    })
    if(stage==Stage.Corners) Text(stringResource(R.string.lab_methods),style=MaterialTheme.typography.bodyMedium)
}
