import com.safecircle.scorert.ScoreRT

/** Run by smoke.sh on a device: load, one request, closed engine, missing model. Any failure exits non-zero. */
fun main(args: Array<String>) {
    val engine = ScoreRT.open(args[0], """{"threads": 2}""")
    println(engine.run("""{"op": "info"}"""))
    val verdict = engine.run("""{"op": "classify", "messages": ["the cat sat on the mat 🙂", "ok"]}""")
    println(verdict)
    check("\"ok\":true" in verdict) { "the model did not classify" }
    engine.close()
    val closed = runCatching { engine.run("{}") }.exceptionOrNull()
    println("after close: ${closed?.message}")
    check(closed != null) { "a closed engine answered" }
    val missing = runCatching { ScoreRT.open("/nonexistent") }.exceptionOrNull()
    println("missing model: $missing")
    check(missing != null) { "a missing model opened" }
}
