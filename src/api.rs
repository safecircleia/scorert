//! The engine and its JSON requests.

use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::choose::{Choice, choose};
use crate::container::{Backing, Container};
use crate::gemma::{Cache, Gemma};
use crate::pool::Pool;
use crate::tokenizer::Tokenizer;
use crate::vigil::Vigil;
use crate::{Error, Result};

const DEFAULT_CONTEXT: usize = 4096;
const MAX_CONTEXT: usize = 32_768;
const DEFAULT_NEW_TOKENS: usize = 128;
/// The most memory the keys and values of a full context may take; a larger model file is refused.
const MAX_CACHE_BYTES: usize = 1 << 31;

#[derive(Deserialize, Default, Clone, Copy)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    /// 0 picks up to four threads.
    pub threads: usize,
    /// Keep activations in f32 instead of quantizing them to int8 for quantized weights.
    pub precise: bool,
    /// Longest prompt kept, in tokens (Gemma). 0 means 4096.
    pub max_context: usize,
    /// Run the layers on the GPU if it can (a build with the `gpu` feature); otherwise the CPU is used.
    pub gpu: bool,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Info {},
    Tokenize {
        text: String,
        #[serde(default)]
        special: bool,
    },
    Classify {
        #[serde(default)]
        messages: Vec<String>,
        text: Option<String>,
    },
    /// Next-token logits of `candidates` after `ids` (for tooling and parity checks).
    Score {
        ids: Vec<u32>,
        candidates: Vec<u32>,
    },
    Generate {
        /// Raw text, control tokens honoured. Only for trusted input.
        prompt: Option<String>,
        /// The system text of the chat template, control tokens honoured. Only for trusted input.
        system: Option<String>,
        /// A user turn for the chat template; control tokens in it are not honoured.
        user: Option<String>,
        max_tokens: Option<usize>,
        /// Return the text token by token: this reply, then one per `next` until `done`. The reply's
        /// `stream` number names it; a new `generate` or `classify` ends it.
        #[serde(default)]
        stream: bool,
    },
    Next {
        stream: u64,
    },
    /// Ends the stream with this number and clears the text it was holding. A stream that is no longer
    /// open is left alone, so one caller cannot end another's.
    Stop {
        stream: u64,
    },
}

impl Options {
    /// Parses `{"threads": 2, "precise": false, "max_context": 4096, "gpu": false}`; every field is optional.
    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text).map_err(|_| Error::new("invalid options"))
    }
}

/// Greedy generation in progress; the prompt and the output so far are in the cache.
pub(crate) struct Generation {
    /// Names the stream, so that `next` cannot continue someone else's.
    id: u64,
    hidden: Vec<f32>,
    output: Vec<u32>,
    limit: usize,
    prompt_tokens: usize,
    /// Bytes of decoded text already returned by streaming.
    sent: usize,
}

impl Generation {
    /// Picks the next token and runs it. Returns why generation ended, once it has.
    fn step(&mut self, net: &Gemma, cache: &mut Cache, int8: bool, pool: &Pool) -> Result<Option<&'static str>> {
        if self.output.len() >= self.limit {
            return Ok(Some("length"));
        }
        let logits = net.logits(&self.hidden, pool);
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(Error::not_a_number());
        }
        let next = (1..logits.len()).fold(0, |best, i| if logits[i] > logits[best] { i } else { best }) as u32;
        if net.cfg.eos.contains(&next) {
            return Ok(Some("stop"));
        }
        self.output.push(next);
        if self.output.len() == self.limit {
            return Ok(Some("length"));
        }
        self.hidden = net.forward(&[next], cache, int8, false, pool);
        Ok(None)
    }

    /// One streamed reply: the text completed since the last one.
    fn chunk(&mut self, tokenizer: &Tokenizer, finish: Option<&str>) -> Value {
        let bytes = tokenizer.decode_bytes(&self.output);
        let end = if finish.is_some() { bytes.len() } else { complete_utf8(&bytes) };
        let text = String::from_utf8_lossy(&bytes[..end]);
        let mut chunk = json!({
            "stream": self.id, "text": text.get(self.sent..).unwrap_or_default(), "done": finish.is_some(),
        });
        self.sent = text.len();
        if let Some(finish) = finish {
            chunk["finish"] = json!(finish);
            chunk["ids"] = json!(self.output);
            chunk["prompt_tokens"] = json!(self.prompt_tokens);
        }
        chunk
    }
}

/// The length of `bytes` without a UTF-8 character at its end that is still missing bytes.
fn complete_utf8(bytes: &[u8]) -> usize {
    for back in 1..=bytes.len().min(3) {
        let byte = bytes[bytes.len() - back];
        if byte >= 0xc0 {
            let needed = match byte {
                0xf0.. => 4,
                0xe0.. => 3,
                _ => 2,
            };
            return if back < needed { bytes.len() - back } else { bytes.len() };
        }
        if byte < 0x80 {
            break;
        }
    }
    bytes.len()
}

#[derive(Deserialize)]
struct ChatSpec {
    r#type: String,
    system: String,
    user_prefix: String,
    max_lines: usize,
    choices: Vec<String>,
}

/// A fixed chat decision: prompt layout and the answers to choose between.
pub(crate) struct Chat {
    user_prefix: String,
    max_lines: usize,
    choices: Vec<String>,
    values: Vec<Value>,
    sequences: Vec<Vec<u32>>,
    head: Vec<u32>,
    tail: Vec<u32>,
    /// head + the start of every user turn; its keys and values are kept between calls.
    pub(crate) pinned: Vec<u32>,
}

pub(crate) enum Model {
    Gemma { net: Box<Gemma>, cache: Cache, chat: Option<Box<Chat>>, generation: Option<Generation> },
    Vigil(Box<Vigil>),
}

/// The GPU, when the options ask for it: in use, or why it is not.
pub(crate) enum Accelerator {
    Off,
    Unavailable(String),
    #[cfg(feature = "gpu")]
    Gpu(std::sync::Arc<crate::gpu::Gpu>),
}

#[cfg(feature = "gpu")]
fn use_gpu(model: &mut Model, pool: &Pool) -> Accelerator {
    let opened = catch_unwind(AssertUnwindSafe(|| {
        let gpu = crate::gpu::Gpu::open()?;
        match model {
            Model::Gemma { net, .. } => net.use_gpu(gpu.clone(), pool)?,
            Model::Vigil(vigil) => vigil.use_gpu(gpu.clone(), pool)?,
        }
        Ok(gpu)
    }));
    match opened {
        Ok(Ok(gpu)) => Accelerator::Gpu(gpu),
        Ok(Err(reason)) => Accelerator::Unavailable(reason),
        Err(_) => Accelerator::Unavailable("internal error while opening the GPU".to_owned()),
    }
}

#[cfg(not(feature = "gpu"))]
fn use_gpu(_: &mut Model, _: &Pool) -> Accelerator {
    Accelerator::Unavailable("this build has no GPU support".to_owned())
}

impl Accelerator {
    /// For `info`: the backend in use, and the device or why the GPU is not used.
    fn describe(&self, info: &mut Value) {
        info["backend"] = json!("cpu");
        match self {
            Accelerator::Off => {}
            Accelerator::Unavailable(reason) => info["gpu_error"] = json!(reason),
            #[cfg(feature = "gpu")]
            Accelerator::Gpu(gpu) => match gpu.failure() {
                Some(reason) => info["gpu_error"] = json!(reason),
                None => {
                    info["backend"] = json!("gpu");
                    info["gpu"] = json!(gpu.adapter);
                }
            },
        }
    }
}

pub struct Engine {
    pub(crate) pool: Pool,
    pub(crate) accelerator: Accelerator,
    /// Streams started so far.
    streams: u64,
    int8: bool,
    max_context: usize,
    name: String,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) model: Model,
}

/// Python's `str.strip()`, which the Gemma chat template applies to message content.
fn strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// Refuses a model whose tokenizer would let typed text become one of the control tokens that frame a
/// prompt.
fn check_control_tokens(tokenizer: &Tokenizer, names: &[&str]) -> Result<()> {
    for name in names {
        match tokenizer.encode(name, true)[..] {
            [id] if !tokenizer.encode(name, false).contains(&id) => {}
            _ => return Err(Error::new(format!("the model's tokenizer does not protect {name}"))),
        }
    }
    Ok(())
}

fn chat_head(tokenizer: &Tokenizer, system: Option<&str>) -> Vec<u32> {
    let system = system.map(|s| format!("{s}\n\n")).unwrap_or_default();
    tokenizer.encode(&format!("<bos><start_of_turn>user\n{system}"), true)
}

fn chat_tail(tokenizer: &Tokenizer) -> Vec<u32> {
    tokenizer.encode("<end_of_turn>\n<start_of_turn>model\n", true)
}

impl Chat {
    fn new(spec: Value, tokenizer: &Tokenizer) -> Result<Self> {
        let spec: ChatSpec = serde_json::from_value(spec).map_err(|e| Error::new(format!("bad decision spec: {e}")))?;
        let bad = || Error::new("bad decision spec");
        if spec.r#type != "choice-chat" || spec.choices.is_empty() || spec.max_lines == 0 {
            return Err(bad());
        }
        let end = *tokenizer.encode("<end_of_turn>", true).first().ok_or_else(bad)?;
        let sequences: Vec<Vec<u32>> = spec
            .choices
            .iter()
            .map(|c| {
                let mut ids = tokenizer.encode(c, false);
                ids.push(end);
                ids
            })
            .collect();
        let mut sorted = sequences.clone();
        sorted.sort();
        sorted.dedup();
        if sorted.len() != sequences.len() || sequences.iter().any(|s| s[..s.len() - 1].contains(&end)) {
            return Err(bad());
        }
        let values = spec.choices.iter().map(|c| serde_json::from_str(c).unwrap_or(Value::Null)).collect();
        let head = chat_head(tokenizer, Some(&spec.system));
        let mut pinned = head.clone();
        pinned.extend(tokenizer.encode(strip(&spec.user_prefix), false));
        Ok(Chat {
            tail: chat_tail(tokenizer),
            user_prefix: spec.user_prefix,
            max_lines: spec.max_lines,
            choices: spec.choices,
            values,
            sequences,
            head,
            pinned,
        })
    }

    /// The prompt for the most recent lines. If they do not fit, the oldest tokens go first: a line is
    /// cut rather than dropped, so that as much as possible of what was said is still read.
    pub(crate) fn prompt(
        &self,
        tokenizer: &Tokenizer,
        lines: &[String],
        max_context: usize,
    ) -> Result<(Vec<u32>, bool)> {
        let recent = &lines[lines.len().saturating_sub(self.max_lines)..];
        let user = format!("{}{}", self.user_prefix, recent.join("\n"));
        let user_ids = tokenizer.encode(strip(&user), false);
        let fixed = self.pinned.len() + self.tail.len() + self.longest_answer();
        let room = max_context.checked_sub(fixed).ok_or_else(|| Error::new("max_context is too small"))?;
        let keep_prefix = self.pinned.len() - self.head.len();
        let (start, rest) = user_ids.split_at(keep_prefix.min(user_ids.len()));
        let dropped = rest.len().saturating_sub(room);
        let mut prompt = self.head.clone();
        prompt.extend_from_slice(start);
        prompt.extend_from_slice(&rest[dropped..]);
        prompt.extend_from_slice(&self.tail);
        Ok((prompt, dropped > 0))
    }

    /// The tokens of the longest answer, the most that choosing one can add after the prompt.
    fn longest_answer(&self) -> usize {
        self.sequences.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// For each answer field that a branch separates cleanly, the probability of each value at that branch,
    /// given what was chosen before it.
    fn scores(&self, choice: &Choice) -> Value {
        let mut scores = Map::new();
        for branch in &choice.branches {
            for key in self.values.iter().filter_map(Value::as_object).flat_map(Map::keys) {
                let label = |i: usize| match self.values[i].get(key)? {
                    Value::String(s) => Some(s.clone()),
                    Value::Array(a) => Some(a.first().and_then(Value::as_str).unwrap_or("none").to_owned()),
                    other => Some(other.to_string()),
                };
                let mut by_value = Map::new();
                let splits = branch.options.iter().all(|(_, p, under)| {
                    let Some(first) = under.first().and_then(|&i| label(i)) else { return false };
                    under.iter().all(|&i| label(i).as_ref() == Some(&first))
                        && by_value.insert(first, json!(p)).is_none()
                });
                if splits && !scores.contains_key(key) {
                    scores.insert(key.to_owned(), Value::Object(by_value));
                }
            }
        }
        Value::Object(scores)
    }
}

#[allow(clippy::too_many_arguments)] // the pieces of one borrowed engine
fn gemma_classify(
    net: &Gemma,
    cache: &mut Cache,
    chat: &Chat,
    tokenizer: &Tokenizer,
    lines: &[String],
    max_context: usize,
    int8: bool,
    pool: &Pool,
) -> Result<Value> {
    let (prompt, truncated) = chat.prompt(tokenizer, lines, max_context)?;
    let cached =
        if prompt.starts_with(&chat.pinned) && cache.tokens.starts_with(&chat.pinned) { chat.pinned.len() } else { 0 };
    cache.truncate(cached);
    cache.reserve(prompt.len() - cached + chat.longest_answer());
    let hidden = net.forward(&prompt[cached..], cache, int8, false, pool);
    let choice = choose(net, cache, hidden, &chat.sequences, int8, pool);
    let evaluated = cache.len() - cached;
    // Only the fixed part of the prompt outlives the call.
    let keep = if cache.tokens.starts_with(&chat.pinned) { chat.pinned.len() } else { 0 };
    cache.truncate(keep);
    // A NaN would otherwise pick the first answer, "low": fail instead of guessing.
    if choice.branches.iter().any(|b| b.options.iter().any(|(_, p, _)| !p.is_finite())) {
        return Err(Error::not_a_number());
    }

    let probability: f32 = choice
        .branches
        .iter()
        .filter_map(|b| b.options.iter().find(|(_, _, under)| under.contains(&choice.index)))
        .map(|(_, p, _)| p)
        .product();
    let branches: Vec<Value> = choice
        .branches
        .iter()
        .map(|b| {
            let options: Vec<Value> = b
                .options
                .iter()
                .map(|(token, p, under)| json!({"token": tokenizer.decode(&[*token]), "p": p, "choices": under}))
                .collect();
            json!({ "options": options })
        })
        .collect();
    Ok(json!({
        "answer": chat.choices[choice.index],
        "result": chat.values[choice.index],
        "probability": probability,
        "scores": chat.scores(&choice),
        "branches": branches,
        "prompt_tokens": prompt.len(),
        "cached_tokens": cached,
        "evaluated_tokens": evaluated,
        "truncated": truncated,
    }))
}

impl Engine {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &Path, options: Options) -> Result<Self> {
        Self::from_container(Container::open(path)?, options)
    }

    /// A model already in memory (the web build).
    pub fn from_backing(backing: Backing, options: Options) -> Result<Self> {
        Self::from_container(Container::new(backing)?, options)
    }

    fn from_container(c: Container, options: Options) -> Result<Self> {
        if c.meta["format"] != 1 {
            return Err(Error::new("unsupported model format version"));
        }
        let tokenizer = Tokenizer::load(&c)?;
        let max_context = match options.max_context {
            0 => DEFAULT_CONTEXT,
            n => n.min(MAX_CONTEXT),
        };
        let too_large = || Error::new("the tokenizer is larger than the model vocabulary");
        let mut model = match c.meta["arch"].as_str() {
            Some("gemma3") => {
                let net = Box::new(Gemma::load(&c)?);
                check_control_tokens(&tokenizer, &["<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"])?;
                if tokenizer.vocab_size() > net.cfg.vocab {
                    return Err(too_large());
                }
                if net.cache_bytes_per_token().saturating_mul(max_context) > MAX_CACHE_BYTES {
                    return Err(Error::new("the model's cache would not fit in memory"));
                }
                let chat = match &c.meta["decision"] {
                    Value::Null => None,
                    spec => Some(Box::new(Chat::new(spec.clone(), &tokenizer)?)),
                };
                Model::Gemma { cache: net.new_cache(), net, chat, generation: None }
            }
            Some("vigil") => {
                check_control_tokens(&tokenizer, &["<bos>", "<eos>"])?;
                let vigil = Box::new(Vigil::load(&c)?);
                if tokenizer.vocab_size() > vigil.vocab() {
                    return Err(too_large());
                }
                Model::Vigil(vigil)
            }
            _ => return Err(Error::new("unknown model architecture")),
        };
        let pool = Pool::new(options.threads)?;
        let accelerator = if options.gpu { use_gpu(&mut model, &pool) } else { Accelerator::Off };
        Ok(Engine {
            pool,
            accelerator,
            streams: 0,
            int8: !options.precise,
            max_context,
            name: c.meta["name"].as_str().unwrap_or_default().to_owned(),
            tokenizer,
            model,
        })
    }

    /// Answers one JSON request with one JSON object: `{"ok": true, ...}` or `{"ok": false, "error": ...}`.
    pub fn run(&mut self, request: &str) -> String {
        #[cfg(not(target_arch = "wasm32"))]
        let started = std::time::Instant::now();
        let workers = self.pool.clone();
        let outcome = catch_unwind(AssertUnwindSafe(|| workers.enter(|| self.call(request))));
        let response = match outcome {
            Ok(Ok(mut value)) => {
                value["ok"] = json!(true);
                #[cfg(not(target_arch = "wasm32"))]
                {
                    value["ms"] = json!(started.elapsed().as_secs_f64() * 1e3);
                }
                value
            }
            Ok(Err(e)) => json!({"ok": false, "error": e.to_string()}),
            Err(_) => {
                self.reset();
                json!({"ok": false, "error": "internal error"})
            }
        };
        #[cfg(feature = "gpu")]
        self.release_gpu();
        response.to_string()
    }

    /// What the GPU does not keep past a request: its copy of the keys and values (the rest of a stream is single
    /// tokens, on the CPU) and, once it has failed, its copy of the weights (the CPU is paging its own in again).
    #[cfg(feature = "gpu")]
    fn release_gpu(&mut self) {
        let failed = matches!(&self.accelerator, Accelerator::Gpu(gpu) if gpu.failure().is_some());
        match &mut self.model {
            Model::Gemma { net, cache, .. } => {
                cache.drop_gpu();
                if failed {
                    net.drop_gpu();
                }
            }
            Model::Vigil(vigil) if failed => vigil.drop_gpu(),
            Model::Vigil(_) => {}
        }
    }

    fn reset(&mut self) {
        // The panic may have come from the GPU's side: leave it alone from now on.
        #[cfg(feature = "gpu")]
        if let Accelerator::Gpu(gpu) = &self.accelerator {
            gpu.fail("internal error");
        }
        if let Model::Gemma { net, cache, generation, .. } = &mut self.model {
            *cache = net.new_cache();
            *generation = None;
        }
    }

    fn call(&mut self, request: &str) -> Result<Value> {
        // serde's messages can quote the input, so report only where parsing failed.
        let request: Request = serde_json::from_str(request)
            .map_err(|e| Error::new(format!("invalid request (line {}, column {})", e.line(), e.column())))?;
        let Engine { pool, accelerator, streams, int8, max_context, name, tokenizer, model } = self;
        let (int8, max_context) = (*int8, *max_context);
        match request {
            Request::Info {} => {
                let (arch, vocab) = match model {
                    Model::Gemma { net, .. } => ("gemma3", net.cfg.vocab),
                    Model::Vigil(_) => ("vigil", tokenizer.vocab_size()),
                };
                let mut info = json!({
                    "arch": arch, "name": name, "vocab": vocab, "threads": pool.threads(),
                    "precise": !int8, "max_context": max_context, "version": env!("CARGO_PKG_VERSION"),
                    "kernels": format!("{:?}", crate::kernels::detect()),
                });
                accelerator.describe(&mut info);
                Ok(info)
            }
            Request::Tokenize { text, special } => Ok(json!({ "ids": tokenizer.encode(&text, special) })),
            Request::Classify { messages, text } => {
                let lines = match (messages.is_empty(), text) {
                    (false, None) => messages,
                    (true, Some(text)) => vec![text],
                    _ => return Err(Error::new("classify takes either non-empty \"messages\" or \"text\"")),
                };
                match model {
                    Model::Gemma { net, cache, chat: Some(chat), generation } => {
                        // An open stream ends here, and its text goes even if this request then fails.
                        if generation.take().is_some() {
                            cache.truncate(0);
                        }
                        gemma_classify(net, cache, chat, tokenizer, &lines, max_context, int8, pool)
                    }
                    Model::Gemma { .. } => Err(Error::new("this model has no decision spec")),
                    Model::Vigil(vigil) => {
                        let d = vigil.classify(tokenizer, &lines.join("\n"), pool)?;
                        let flags: Vec<&str> = d
                            .categories
                            .iter()
                            .filter(|(_, _, flagged)| *flagged)
                            .map(|(c, _, _)| c.as_str())
                            .collect();
                        let scores: Map<String, Value> =
                            d.categories.iter().map(|(c, p, _)| (c.clone(), json!(p))).collect();
                        Ok(json!({
                            "flags": flags, "scores": scores, "benign": d.benign, "severity": d.severity,
                            "state_tokens": d.tokens, "truncated": d.truncated,
                        }))
                    }
                }
            }
            Request::Score { ids, candidates } => {
                let Model::Gemma { net, cache, generation, .. } = model else {
                    return Err(Error::new("only Gemma models score tokens"));
                };
                let vocab = net.cfg.vocab as u32;
                if ids.is_empty() || ids.len() > max_context || ids.iter().chain(&candidates).any(|&id| id >= vocab) {
                    return Err(Error::new("ids must be non-empty, within max_context and inside the vocabulary"));
                }
                *generation = None;
                cache.truncate(0);
                cache.reserve(ids.len());
                let hidden = net.forward(&ids, cache, int8, false, pool);
                cache.truncate(0);
                let logits: Vec<f32> = candidates.iter().map(|&t| net.logit(&hidden, t)).collect();
                if logits.iter().any(|v| !v.is_finite()) {
                    return Err(Error::not_a_number());
                }
                Ok(json!({ "logits": logits }))
            }
            Request::Generate { prompt, system, user, max_tokens, stream } => {
                let Model::Gemma { net, cache, generation, .. } = model else {
                    return Err(Error::new("only Gemma models generate text"));
                };
                let ids = match (prompt, user) {
                    (Some(prompt), None) if system.is_none() => tokenizer.encode(&prompt, true),
                    (None, Some(user)) => {
                        let mut ids = chat_head(tokenizer, system.as_deref());
                        ids.extend(tokenizer.encode(strip(&user), false));
                        ids.extend(chat_tail(tokenizer));
                        ids
                    }
                    _ => {
                        return Err(Error::new(
                            "generate takes either \"prompt\" or \"user\" (with optional \"system\")",
                        ));
                    }
                };
                if ids.is_empty() || ids.len() >= max_context {
                    return Err(Error::new("the prompt is empty or longer than max_context"));
                }
                if ids.iter().any(|&id| id as usize >= net.cfg.vocab) {
                    return Err(Error::new("the prompt has tokens outside the model vocabulary"));
                }
                let limit = max_tokens.unwrap_or(DEFAULT_NEW_TOKENS).min(max_context - ids.len());
                *generation = None;
                cache.truncate(0);
                cache.reserve(ids.len() + limit);
                let hidden = net.forward(&ids, cache, int8, false, pool);
                *streams += 1;
                let prompt_tokens = ids.len();
                let mut run = Generation { id: *streams, hidden, output: Vec::new(), limit, prompt_tokens, sent: 0 };
                if stream {
                    let finish = run.step(net, cache, int8, pool).inspect_err(|_| cache.truncate(0))?;
                    let chunk = run.chunk(tokenizer, finish);
                    match finish {
                        None => *generation = Some(run),
                        Some(_) => cache.truncate(0),
                    }
                    return Ok(chunk);
                }
                let finish = loop {
                    if let Some(finish) = run.step(net, cache, int8, pool).inspect_err(|_| cache.truncate(0))? {
                        break finish;
                    }
                };
                cache.truncate(0);
                Ok(json!({
                    "text": tokenizer.decode(&run.output), "ids": run.output, "prompt_tokens": ids.len(),
                    "finish": finish,
                }))
            }
            Request::Next { stream } => {
                let idle = || Error::new("that stream is not open");
                let Model::Gemma { net, cache, generation, .. } = model else {
                    return Err(idle());
                };
                let run = generation.as_mut().filter(|run| run.id == stream).ok_or_else(idle)?;
                let finish = match run.step(net, cache, int8, pool) {
                    Ok(finish) => finish,
                    Err(error) => {
                        *generation = None;
                        cache.truncate(0);
                        return Err(error);
                    }
                };
                let chunk = run.chunk(tokenizer, finish);
                if finish.is_some() {
                    *generation = None;
                    cache.truncate(0);
                }
                Ok(chunk)
            }
            Request::Stop { stream } => {
                if let Model::Gemma { cache, generation, .. } = model
                    && generation.as_ref().is_some_and(|run| run.id == stream)
                {
                    *generation = None;
                    cache.truncate(0);
                }
                Ok(json!({}))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn streaming_holds_back_unfinished_characters() {
        let text = "a€🙂".as_bytes();
        let complete: Vec<usize> = (0..=text.len()).map(|n| super::complete_utf8(&text[..n])).collect();
        assert_eq!(complete, [0, 1, 1, 1, 4, 4, 4, 4, 8]);
        // Stray continuation bytes can never be completed, so they are not held.
        assert_eq!(super::complete_utf8(&[b'a', 0x80, 0x80, 0x80]), 4);
    }
}
