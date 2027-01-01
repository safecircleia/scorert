/* ScoreRT C ABI. Requests and responses are JSON (see README.md). */
#ifndef SCORERT_H
#define SCORERT_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ScoreRTEngine ScoreRTEngine;

/* Opens a model file. options_json may be NULL. On failure returns NULL and, when error_out is not
 * NULL, stores a JSON error there. */
ScoreRTEngine *scorert_open(const char *model_path, const char *options_json, char **error_out);

/* Runs one request and returns a JSON response. Calls on one engine are serialised. */
char *scorert_run(ScoreRTEngine *engine, const char *request_json);

/* Frees a string returned by this library. NULL is ignored. */
void scorert_string_free(char *text);

/* Frees an engine. It must not be in use. NULL is ignored. */
void scorert_close(ScoreRTEngine *engine);

#ifdef __cplusplus
}
#endif

#endif /* SCORERT_H */
