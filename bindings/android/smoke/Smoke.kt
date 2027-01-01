import com.safecircle.scorert.ScoreRT

/** Run by smoke.sh on a device: load, one request, closed engine, missing model. */
fun main(args: Array<String>) {
    val engine = ScoreRT.open(args[0], """{"threads": 2}""")
    println(engine.run("""{"op": "info"}"""))
    println(engine.run("""{"op": "classify", "messages": ["the cat sat on the mat 🙂", "ok"]}"""))
    engine.close()
    println("after close: " + runCatching { engine.run("{}") }.exceptionOrNull()?.message)
    println("missing model: " + runCatching { ScoreRT.open("/nonexistent") }.exceptionOrNull())
}
