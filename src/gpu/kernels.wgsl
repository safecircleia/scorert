// The layers' kernels other than the matrix products (matmul.rs). All arrays of vec4 are rows of f32 taken four at a
// time; the entry points are separate pipelines, so variables of different kernels share binding numbers.

// The polynomials of src/math.rs, so that both backends round the same functions. Shading languages bound the
// precision of their own exp and tanh loosely.
fn exp4(v: vec4<f32>) -> vec4<f32> {
    let x = clamp(v, vec4<f32>(-87.3), vec4<f32>(88.3));
    let n = floor(x * 1.442695 + 0.5);
    let r = x - n * 0.693359375 + n * 2.12194440e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * (0.008333334 + r * 0.001388889)))));
    return p * bitcast<vec4<f32>>((vec4<i32>(n) + 127) << vec4<u32>(23u));
}

fn tanh4(v: vec4<f32>) -> vec4<f32> {
    let x = clamp(v, vec4<f32>(-7.905311), vec4<f32>(7.905311));
    let x2 = x * x;
    let p = x * (4.8935246e-3 + x2 * (6.3726193e-4 + x2 * (1.4857224e-5 + x2 * (5.122297e-8
        + x2 * (-8.604672e-11 + x2 * (2.000188e-13 + x2 * -2.7607685e-16))))));
    let q = 4.893525e-3 + x2 * (2.2684346e-3 + x2 * (1.1853471e-4 + x2 * 1.1982585e-6));
    return p / q;
}

fn erf4(x: vec4<f32>) -> vec4<f32> {
    let a = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t * (0.2548296 + t * (-0.28449672 + t * (1.4214138 + t * (-1.453152 + t * 1.0614054))));
    let value = 1.0 - poly * exp4(-a * a);
    return select(value, -value, x < vec4<f32>(0.0));
}

// Normalisation of each row: RMSNorm scaled by `w` (already 1 + weight), or LayerNorm scaled by `w`. A workgroup
// takes one row, its invocations the row's quads in turns.
struct Rows { rows: u32, quads: u32, eps: f32 }
@group(0) @binding(0) var<storage, read> norm_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> norm_y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> norm_w: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> norm_p: Rows;
var<workgroup> parts: array<f32, 64>;

fn sum_parts() -> f32 {
    var sum = 0.0;
    for (var j = 0u; j < 64u; j++) { sum += parts[j]; }
    return sum;
}

@compute @workgroup_size(64)
fn rms_norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = group.x * norm_p.quads;
    var sum = 0.0;
    for (var i = lane; i < norm_p.quads; i += 64u) { sum += dot(norm_x[first + i], norm_x[first + i]); }
    parts[lane] = sum;
    workgroupBarrier();
    let scale = inverseSqrt(sum_parts() / f32(norm_p.quads * 4u) + norm_p.eps);
    for (var i = lane; i < norm_p.quads; i += 64u) { norm_y[first + i] = norm_x[first + i] * scale * norm_w[i]; }
}

@compute @workgroup_size(64)
fn layer_norm(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = group.x * norm_p.quads;
    let n = f32(norm_p.quads * 4u);
    var sum = 0.0;
    for (var i = lane; i < norm_p.quads; i += 64u) { sum += dot(norm_x[first + i], vec4<f32>(1.0)); }
    parts[lane] = sum;
    workgroupBarrier();
    let mean = sum_parts() / n;
    workgroupBarrier();
    var squares = 0.0;
    for (var i = lane; i < norm_p.quads; i += 64u) {
        let d = norm_x[first + i] - mean;
        squares += dot(d, d);
    }
    parts[lane] = squares;
    workgroupBarrier();
    let scale = inverseSqrt(sum_parts() / n + norm_p.eps);
    for (var i = lane; i < norm_p.quads; i += 64u) { norm_y[first + i] = (norm_x[first + i] - mean) * scale * norm_w[i]; }
}

// RoPE on each head of each token, after an RMSNorm of the head for Gemma. Row t of `table` holds the cosines and
// then the sines of token t, computed on the CPU.
struct Heads { tokens: u32, heads: u32, quads: u32, stride: u32, base: u32, eps: f32 }
@group(0) @binding(0) var<storage, read_write> rope_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> rope_table: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> rope_p: Heads;
@group(0) @binding(3) var<storage, read> rope_w: array<vec4<f32>>;

@compute @workgroup_size(64)
fn rope_norm(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= rope_p.tokens * rope_p.heads) { return; }
    let t = id.x / rope_p.heads;
    let first = rope_p.base + t * rope_p.stride + (id.x % rope_p.heads) * rope_p.quads;
    var sum = 0.0;
    for (var i = 0u; i < rope_p.quads; i++) { sum += dot(rope_x[first + i], rope_x[first + i]); }
    let scale = inverseSqrt(sum / f32(rope_p.quads * 4u) + rope_p.eps);
    let half = rope_p.quads / 2u;
    for (var i = 0u; i < half; i++) {
        let a = rope_x[first + i] * scale * rope_w[i];
        let b = rope_x[first + half + i] * scale * rope_w[half + i];
        let c = rope_table[t * rope_p.quads + i];
        let s = rope_table[t * rope_p.quads + half + i];
        rope_x[first + i] = a * c - b * s;
        rope_x[first + half + i] = b * c + a * s;
    }
}

@compute @workgroup_size(64)
fn rope(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= rope_p.tokens * rope_p.heads) { return; }
    let t = id.x / rope_p.heads;
    let first = rope_p.base + t * rope_p.stride + (id.x % rope_p.heads) * rope_p.quads;
    let half = rope_p.quads / 2u;
    for (var i = 0u; i < half; i++) {
        let a = rope_x[first + i];
        let b = rope_x[first + half + i];
        let c = rope_table[t * rope_p.quads + i];
        let s = rope_table[t * rope_p.quads + half + i];
        rope_x[first + i] = a * c - b * s;
        rope_x[first + half + i] = b * c + a * s;
    }
}

// Attention over the keys and values of every token so far. Token t of this batch is at position `start + t` and
// sees the keys from `span(t).x` to `span(t).y`; `window` 0 means all of them. Scores are [tokens * heads, cap].
struct Attention {
    tokens: u32, heads: u32, kv_heads: u32, quads: u32,
    q_base: u32, q_stride: u32, k_base: u32, k_stride: u32,
    v_base: u32, v_stride: u32, start: u32, keys: u32,
    window: u32, causal: u32, cap: u32, scale: f32,
}
@group(0) @binding(0) var<uniform> at: Attention;

fn span(t: u32) -> vec2<u32> {
    let position = at.start + t;
    var first = 0u;
    var end = at.keys;
    if (at.causal == 1u) { end = position + 1u; }
    if (at.window > 0u) {
        if (at.causal == 1u) {
            if (end > at.window) { first = end - at.window; }
        } else {
            if (position > at.window) { first = position - at.window; }
            end = min(end, position + at.window + 1u);
        }
    }
    return vec2<u32>(first, end);
}

// Groups of four keys scored for each row: enough to cover any token's window from a multiple of four.
fn groups_per_row() -> u32 {
    var groups = (at.keys + 3u) / 4u;
    if (at.window > 0u) {
        var reach = at.window;
        if (at.causal == 0u) { reach = 2u * at.window + 1u; }
        groups = min(groups, (reach + 6u) / 4u);
    }
    return groups;
}

@group(0) @binding(1) var<storage, read> score_q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> score_k: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> score_s: array<vec4<f32>>;

@compute @workgroup_size(64)
fn scores(@builtin(global_invocation_id) id: vec3<u32>) {
    let groups = groups_per_row();
    let row = id.x / groups;
    if (row >= at.tokens * at.heads) { return; }
    let t = row / at.heads;
    let h = row % at.heads;
    let seen = span(t);
    let first = (seen.x & 0xfffffffcu) + (id.x % groups) * 4u;
    if (first >= seen.y) { return; }
    let q = at.q_base + t * at.q_stride + h * at.quads;
    let k = at.k_base + (h / (at.heads / at.kv_heads)) * at.quads;
    var sums = vec4<f32>(0.0);
    for (var i = 0u; i < at.quads; i++) {
        let keys = mat4x4<f32>(
            score_k[first * at.k_stride + k + i],
            score_k[(first + 1u) * at.k_stride + k + i],
            score_k[(first + 2u) * at.k_stride + k + i],
            score_k[(first + 3u) * at.k_stride + k + i],
        );
        sums += score_q[q + i] * keys;
    }
    score_s[row * (at.cap / 4u) + first / 4u] = sums * at.scale;
}

// Softmax of each row of scores over the keys its token sees: a workgroup takes one row, its invocations the keys
// in turns.
@group(0) @binding(1) var<storage, read_write> softmax_s: array<f32>;
var<workgroup> tops: array<f32, 64>;
var<workgroup> totals: array<f32, 64>;

@compute @workgroup_size(64)
fn softmax(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let seen = span(group.x / at.heads);
    let row = group.x * at.cap;
    var top = -3.4e38;
    for (var j = seen.x + lane; j < seen.y; j += 64u) { top = max(top, softmax_s[row + j]); }
    tops[lane] = top;
    workgroupBarrier();
    for (var i = 0u; i < 64u; i++) { top = max(top, tops[i]); }
    var total = 0.0;
    for (var j = seen.x + lane; j < seen.y; j += 64u) {
        let e = exp4(vec4<f32>(softmax_s[row + j] - top)).x;
        softmax_s[row + j] = e;
        total += e;
    }
    totals[lane] = total;
    workgroupBarrier();
    total = 0.0;
    for (var i = 0u; i < 64u; i++) { total += totals[i]; }
    for (var j = seen.x + lane; j < seen.y; j += 64u) { softmax_s[row + j] /= total; }
}

@group(0) @binding(1) var<storage, read> mix_s: array<f32>;
@group(0) @binding(2) var<storage, read> mix_v: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> mix_out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn mix_values(@builtin(global_invocation_id) id: vec3<u32>) {
    let per_token = at.heads * at.quads;
    let t = id.x / per_token;
    if (t >= at.tokens) { return; }
    let h = (id.x % per_token) / at.quads;
    let i = (id.x % per_token) % at.quads;
    let seen = span(t);
    let row = (t * at.heads + h) * at.cap;
    let v = at.v_base + (h / (at.heads / at.kv_heads)) * at.quads + i;
    var sum = vec4<f32>(0.0);
    for (var j = seen.x; j < seen.y; j++) { sum += mix_s[row + j] * mix_v[j * at.v_stride + v]; }
    mix_out[id.x] = sum;
}

// Element by element: `add` is a += b; `gate_tanh` is a = gelu_tanh(a) * b (Gemma's MLP); `gate_erf` is
// b = gelu_erf(left) * right for the two halves of each row of a (ModernBERT's MLP, `quads` per half).
struct Items { count: u32, quads: u32 }
@group(0) @binding(0) var<storage, read_write> add_a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> add_b: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> items: Items;

@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= items.count) { return; }
    add_a[id.x] += add_b[id.x];
}

@compute @workgroup_size(64)
fn gate_tanh(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= items.count) { return; }
    let x = add_a[id.x];
    let gelu = 0.5 * x * (1.0 + tanh4(0.7978846 * (x + 0.044715 * x * x * x)));
    add_a[id.x] = gelu * add_b[id.x];
}

@group(0) @binding(0) var<storage, read> gate_in: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> gate_out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn gate_erf(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= items.count) { return; }
    let row = id.x / items.quads;
    let i = id.x % items.quads;
    let x = gate_in[row * items.quads * 2u + i];
    let gelu = 0.5 * x * (1.0 + erf4(x * 0.70710677));
    gate_out[id.x] = gelu * gate_in[row * items.quads * 2u + items.quads + i];
}

// The sums of a matrix product whose blocks were split over `parts` workgroups (matmul.rs).
struct Partials { count: u32, parts: u32, offset: u32 }
@group(0) @binding(0) var<storage, read> partial_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> partial_out: array<f32>;
@group(0) @binding(2) var<uniform> partial_p: Partials;

@compute @workgroup_size(64)
fn add_partials(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= partial_p.count) { return; }
    var sum = 0.0;
    for (var k = 0u; k < partial_p.parts; k++) { sum += partial_in[k * partial_p.count + id.x]; }
    partial_out[partial_p.offset + id.x] = sum;
}
