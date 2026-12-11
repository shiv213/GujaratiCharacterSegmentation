plugins {
    id("org.jetbrains.kotlin.jvm")
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    jvmToolchain(17)
}

dependencies {
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")
    // JVM build of the same ONNX Runtime version as the app's onnxruntime-android.
    testImplementation("com.microsoft.onnxruntime:onnxruntime:1.22.0")
}

tasks.withType<Test>().configureEach {
    // Lets RasterFixtureTest find <repo>/shared/raster_fixtures.json (golden output of ml/).
    systemProperty("gujhw.repoRoot", rootProject.projectDir.resolve("../..").canonicalPath)
    testLogging { events("skipped", "failed"); showStandardStreams = true }
}
