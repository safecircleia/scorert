export interface Options {
  /** Ignored in the browser: it runs on one thread. */
  threads?: number;
  precise?: boolean;
  max_context?: number;
}

export type ScoreRTRequest =
  | { op: "info" }
  | { op: "tokenize"; text: string; special?: boolean }
  | { op: "classify"; messages: string[] }
  | { op: "classify"; text: string }
  | { op: "generate"; prompt: string; max_tokens?: number; stream?: boolean }
  | { op: "generate"; user: string; system?: string; max_tokens?: number; stream?: boolean }
  | { op: "next"; stream: number }
  | { op: "stop"; stream: number };

/** One JSON reply. A failed request has `ok: false` and an `error` message. */
export type ScoreRTReply = { ok: boolean; error?: string } & Record<string, unknown>;

export interface ScoreRT {
  /**
   * Blocks, so call it from a worker. Throws only if the runtime itself crashed; load the model again
   * then.
   */
  run(request: ScoreRTRequest): ScoreRTReply;
  /** Wasm memory in use, which never shrinks. */
  memoryBytes(): number;
  free(): void;
}

/** Loads a model file: a `fetch()` response, or a `File` from OPFS or a file input. */
export function load(source: Response | Blob, options?: Options): Promise<ScoreRT>;
