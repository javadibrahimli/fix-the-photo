#!/bin/bash
set -e
cd "$(dirname "$0")/../.."
: "${OPENCV_JAR:?set OPENCV_JAR to the OpenPnP 4.9 desktop jar}"
lib=$(echo "$HOME"/.gradle/wrapper/dists/gradle-8.13-bin/*/gradle-8.13/lib)
base=app/src/main/java/com/fixthephoto/mobile
work=$(mktemp -d)
cp="$OPENCV_JAR:$(echo "$lib"/kotlin-stdlib-2*.jar):$(echo "$lib"/kotlinx-coroutines-core-jvm-*.jar)"
sed '/^enum class GeometryMode/,$d' "$base/domain/Models.kt" > "$work/Domain.kt"
src=$base/data/scan
extra=()
if [ -e "$src/PaperLines.kt" ] && [ -z "${BASELINE:-}" ]; then extra+=("$src/PaperLines.kt"); fi
java -cp "$lib/*" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler -no-stdlib -no-reflect -cp "$cp" -d "$work/classes" "$work/Domain.kt" tools/corners/Measure.kt "$src"/{Cv,Surface,PageChecks,TextGeometry,ScreenWindow}.kt "${BASELINE:-$src/PageDetector.kt}" "${extra[@]}"
java -Xmx1500m -cp "$work/classes:$cp" com.fixthephoto.mobile.data.scan.MeasureKt "$@"
