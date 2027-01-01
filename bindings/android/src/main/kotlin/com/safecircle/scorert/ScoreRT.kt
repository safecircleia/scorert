package com.safecircle.scorert

/**
 * One loaded model. Requests and responses are JSON (see scorert's README). Calls block, so make them
 * off the main thread. Loading and running throw [RuntimeException] only for failures that the JSON
 * response cannot carry, such as a model that does not open.
 */
class ScoreRT private constructor(private var handle: Long) : AutoCloseable {
    @Synchronized
    fun run(request: String): String {
        check(handle != 0L) { "the engine is closed" }
        return nativeRun(handle, request)
    }

    @Synchronized
    override fun close() {
        if (handle != 0L) {
            nativeClose(handle)
            handle = 0
        }
    }

    private external fun nativeRun(handle: Long, request: String): String

    private external fun nativeClose(handle: Long)

    companion object {
        init {
            System.loadLibrary("scorert")
        }

        /** Loads the model at [path]; [options] is e.g. `{"threads": 4}`. */
        @JvmStatic
        fun open(path: String, options: String = "{}"): ScoreRT = ScoreRT(nativeOpen(path, options))

        @JvmStatic
        private external fun nativeOpen(path: String, options: String): Long
    }
}
