#include <dlfcn.h>
#include <jni.h>
#include <memory>
#include <string>

namespace {
struct TessBaseAPI;
struct TessResultIterator;
struct ETEXT_DESC;

template <typename T>
T symbol(void* library, const char* name) {
    return library ? reinterpret_cast<T>(dlsym(library, name)) : nullptr;
}

// Tesseract4Android packages the engine for every app ABI. Its public C API
// supplies the OSD confidence and word confidences used by the desktop experiment.
struct Tesseract {
    void* library = dlopen("libtesseract.so", RTLD_NOW | RTLD_LOCAL);
    decltype(auto) static get() {
        static const Tesseract instance;
        return (instance);
    }

    TessBaseAPI* (*create)() = symbol<decltype(create)>(library, "TessBaseAPICreate");
    void (*destroy)(TessBaseAPI*) = symbol<decltype(destroy)>(library, "TessBaseAPIDelete");
    int (*init)(TessBaseAPI*, const char*, const char*, int) =
        symbol<decltype(init)>(library, "TessBaseAPIInit2");
    void (*set_mode)(TessBaseAPI*, int) = symbol<decltype(set_mode)>(library, "TessBaseAPISetPageSegMode");
    void (*set_image)(TessBaseAPI*, const unsigned char*, int, int, int, int) =
        symbol<decltype(set_image)>(library, "TessBaseAPISetImage");
    void (*set_dpi)(TessBaseAPI*, int) = symbol<decltype(set_dpi)>(library, "TessBaseAPISetSourceResolution");
    int (*detect)(TessBaseAPI*, int*, float*, const char**, float*) =
        symbol<decltype(detect)>(library, "TessBaseAPIDetectOrientationScript");
    int (*recognize)(TessBaseAPI*, ETEXT_DESC*) = symbol<decltype(recognize)>(library, "TessBaseAPIRecognize");
    void (*clear)(TessBaseAPI*) = symbol<decltype(clear)>(library, "TessBaseAPIClear");
    void (*reset_classifier)(TessBaseAPI*) =
        symbol<decltype(reset_classifier)>(library, "TessBaseAPIClearAdaptiveClassifier");
    ETEXT_DESC* (*monitor)() = symbol<decltype(monitor)>(library, "TessMonitorCreate");
    void (*deadline)(ETEXT_DESC*, int) = symbol<decltype(deadline)>(library, "TessMonitorSetDeadlineMSecs");
    void (*destroy_monitor)(ETEXT_DESC*) = symbol<decltype(destroy_monitor)>(library, "TessMonitorDelete");
    TessResultIterator* (*iterator)(TessBaseAPI*) = symbol<decltype(iterator)>(library, "TessBaseAPIGetIterator");
    void (*destroy_iterator)(TessResultIterator*) =
        symbol<decltype(destroy_iterator)>(library, "TessResultIteratorDelete");
    char* (*word)(const TessResultIterator*, int) = symbol<decltype(word)>(library, "TessResultIteratorGetUTF8Text");
    float (*confidence)(const TessResultIterator*, int) =
        symbol<decltype(confidence)>(library, "TessResultIteratorConfidence");
    int (*next)(TessResultIterator*, int) = symbol<decltype(next)>(library, "TessResultIteratorNext");
    void (*destroy_text)(const char*) = symbol<decltype(destroy_text)>(library, "TessDeleteText");

    bool available() const {
        return create && destroy && init && set_mode && set_image && set_dpi && detect &&
            recognize && clear && reset_classifier && monitor && deadline && destroy_monitor &&
            iterator && destroy_iterator && word && confidence && next && destroy_text;
    }
};

bool set_gray(JNIEnv* env, TessBaseAPI* engine, jbyteArray pixels, jint width, jint height) {
    if (width < 1 || height < 1 || static_cast<long long>(width) * height != env->GetArrayLength(pixels)) {
        return false;
    }
    auto* data = env->GetByteArrayElements(pixels, nullptr);
    if (!data) return false;
    const auto& api = Tesseract::get();
    api.set_image(engine, reinterpret_cast<const unsigned char*>(data), width, height, 1, width);
    env->ReleaseByteArrayElements(pixels, data, JNI_ABORT);
    api.set_dpi(engine, 150);
    return true;
}
} // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_fixthephoto_mobile_data_scan_TesseractBridge_open(
    JNIEnv* env, jobject, jstring path, jboolean osd) {
    const auto& api = Tesseract::get();
    if (!api.available()) return 0;
    std::unique_ptr<TessBaseAPI, decltype(api.destroy)> owner(api.create(), api.destroy);
    if (!owner) return 0;
    const char* directory = env->GetStringUTFChars(path, nullptr);
    if (!directory) return 0;
    const int result = api.init(owner.get(), directory, osd ? "osd" : "eng", osd ? 0 : 1);
    env->ReleaseStringUTFChars(path, directory);
    if (result != 0) return 0;
    api.set_mode(owner.get(), osd ? 0 : 11);
    return reinterpret_cast<jlong>(owner.release());
}

extern "C" JNIEXPORT void JNICALL
Java_com_fixthephoto_mobile_data_scan_TesseractBridge_close(JNIEnv*, jobject, jlong handle) {
    Tesseract::get().destroy(reinterpret_cast<TessBaseAPI*>(handle));
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_fixthephoto_mobile_data_scan_TesseractBridge_orientation(
    JNIEnv* env, jobject, jlong handle, jbyteArray pixels, jint width, jint height) {
    auto* engine = reinterpret_cast<TessBaseAPI*>(handle);
    if (!set_gray(env, engine, pixels, width, height)) return nullptr;
    int degrees = 0;
    float confidence = 0;
    const auto& api = Tesseract::get();
    if (!api.detect(engine, &degrees, &confidence, nullptr, nullptr)) return nullptr;
    const jfloat result[] = {static_cast<jfloat>((360 - degrees) % 360), confidence};
    auto array = env->NewFloatArray(2);
    if (array) env->SetFloatArrayRegion(array, 0, 2, result);
    return array;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_fixthephoto_mobile_data_scan_TesseractBridge_words(
    JNIEnv* env, jobject, jlong handle, jbyteArray pixels, jint width, jint height) {
    const auto& api = Tesseract::get();
    auto* engine = reinterpret_cast<TessBaseAPI*>(handle);
    api.clear(engine);
    api.reset_classifier(engine);
    if (!set_gray(env, engine, pixels, width, height)) return nullptr;
    const std::unique_ptr<ETEXT_DESC, decltype(api.destroy_monitor)> monitor(api.monitor(), api.destroy_monitor);
    if (!monitor) return nullptr;
    api.deadline(monitor.get(), 5000);
    if (api.recognize(engine, monitor.get()) != 0) return nullptr;
    const std::unique_ptr<TessResultIterator, decltype(api.destroy_iterator)> words(api.iterator(engine), api.destroy_iterator);
    if (!words) return nullptr;

    constexpr int word_level = 3;
    std::string rows;
    do {
        const float certainty = api.confidence(words.get(), word_level);
        if (certainty < 55.0f) continue;
        const std::unique_ptr<char, decltype(api.destroy_text)> token(api.word(words.get(), word_level), api.destroy_text);
        if (!token || !*token) continue;
        rows.append(std::to_string(certainty)).append("\t");
        for (const char* p = token.get(); *p; ++p) {
            if (*p != '\t' && *p != '\r' && *p != '\n') rows.push_back(*p);
        }
        rows.push_back('\n');
    } while (rows.size() < 512 * 1024 && api.next(words.get(), word_level));

    auto array = env->NewByteArray(static_cast<jsize>(rows.size()));
    if (array && !rows.empty()) {
        env->SetByteArrayRegion(array, 0, static_cast<jsize>(rows.size()), reinterpret_cast<const jbyte*>(rows.data()));
    }
    return array;
}
