plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

// Repo layout: <repo>/apps/android/app -> <repo>
val repoRoot: File = rootProject.projectDir.resolve("../..").canonicalFile

/** Which recognizer to bundle: `int8` (default, ~2 MB) or `fp32` (~8 MB). `-Pgujhw.model=fp32` */
val modelVariant: String = (findProperty("gujhw.model") as String?) ?: "int8"
val modelFile = if (modelVariant == "fp32") "gujarati_hw.onnx" else "gujarati_hw.int8.onnx"

/** Word list trimming for the bundled Suggester (full lists are 100k words / 200k bigrams). */
val maxWords = 40_000
val maxBigrams = 40_000

/**
 * Syncs into src/main/assets/ (all git-ignored), skipping anything missing:
 *  - model/<modelFile>, model/labels.json, model/meta.json  (no model => MockRecognizer)
 *  - shared/charset.json
 *  - data/wordlist/gu_freq.tsv (top [maxWords]) and gu_bigrams.tsv (top [maxBigrams] pairs whose
 *    words are both in the trimmed vocabulary). Same behaviour as scripts/sync_model.sh.
 */
val syncModel by tasks.registering {
    description = "Copy the exported ONNX model, labels, charset and trimmed word lists into app assets."
    val assetsDir = layout.projectDirectory.dir("src/main/assets").asFile
    val modelDir = repoRoot.resolve("model")
    val wordDir = repoRoot.resolve("data/wordlist")
    val sources = listOf(
        modelDir.resolve(modelFile), modelDir.resolve("labels.json"), modelDir.resolve("meta.json"),
        repoRoot.resolve("shared/charset.json"), wordDir.resolve("gu_freq.tsv"), wordDir.resolve("gu_bigrams.tsv"),
    )
    inputs.files(sources.filter { it.exists() })
    inputs.property("modelFile", modelFile)
    outputs.dir(assetsDir)
    doLast {
        assetsDir.mkdirs()
        // Only one model variant in the APK.
        listOf("gujarati_hw.onnx", "gujarati_hw.int8.onnx").filter { it != modelFile }
            .forEach { assetsDir.resolve(it).delete() }
        for (f in sources.take(4)) if (f.exists()) f.copyTo(assetsDir.resolve(f.name), overwrite = true)
        val freq = wordDir.resolve("gu_freq.tsv")
        if (freq.exists()) {
            val lines = freq.useLines { seq -> seq.filter { it.isNotBlank() }.take(maxWords).toList() }
            assetsDir.resolve("gu_freq.tsv").writeText(lines.joinToString("\n", postfix = "\n"))
            val vocab = lines.mapTo(HashSet()) { it.substringBefore('\t') }
            val bi = wordDir.resolve("gu_bigrams.tsv")
            if (bi.exists()) {
                val kept = bi.useLines { seq ->
                    seq.filter { line ->
                        val p = line.split('\t')
                        p.size >= 3 && p[0] in vocab && p[1] in vocab
                    }.take(maxBigrams).toList()
                }
                assetsDir.resolve("gu_bigrams.tsv").writeText(kept.joinToString("\n", postfix = "\n"))
            }
        }
    }
}

android {
    namespace = "com.example.gujaratihw"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.example.gujaratihw"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk {
            // ONNX Runtime ships ~4 ABIs of native code; real devices only need arm64.
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        debug {
            // Emulator (x86_64) support for debug builds only.
            ndk { abiFilters += listOf("x86_64") }
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        // Store .so compressed in the APK (smaller download; extracted on install).
        jniLibs { useLegacyPackaging = true }
    }

    androidResources {
        noCompress += listOf("onnx")
    }

    testOptions {
        unitTests {
            isIncludeAndroidResources = true
            all {
                // Lets the rasterizer test find <repo>/shared/raster_fixtures.json.
                it.systemProperty("gujhw.repoRoot", repoRoot.absolutePath)
            }
        }
    }
}

kotlin {
    jvmToolchain(17)
}

tasks.named("preBuild") { dependsOn(syncModel) }

// `./gradlew testDebugUnitTest` also runs the pure-JVM :core tests (rasterizer, softmax/top-k, ...).
tasks.matching { it.name == "testDebugUnitTest" }.configureEach { dependsOn(":core:test") }

dependencies {
    implementation(project(":core"))

    implementation("androidx.core:core-ktx:1.16.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.9.2")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.2")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")

    val composeBom = platform("androidx.compose:compose-bom:2025.08.00")
    implementation(composeBom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core")
    debugImplementation("androidx.compose.ui:ui-tooling")

    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.22.0")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.16")
    testImplementation("androidx.test:core:1.6.1")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.10.2")
}
