//! The matrix products, nearly all of the arithmetic of a forward pass. The shader is generated, because the number
//! of input rows each invocation takes (`tile`) fixes the size of its arrays.
//!
//! `y[(base + t) * rows + r] = dot(weight row r, x[t])` for the `n` rows of `x`. Each invocation holds one weight row
//! and `tile` inputs, so that each weight is decoded once for all of them; many rows per invocation spill registers
//! and are slower (measured on an integrated GPU: 8, 16 or 32 inputs are best, depending on the matrix).
//!
//! A matrix with few rows leaves most of the GPU idle, so its blocks can be split over `parts` workgroups: each writes
//! the sums of its blocks to `y[(part * n + t) * rows + r]` (`base` is then 0), which `add_partials` adds. A whole
//! workgroup takes the same blocks, so that the inputs are still read once for all of its invocations.

/// How a weight matrix is stored, in the layout of the model file.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    /// 32-value blocks of int4 with an f16 scale each.
    Q4,
    F16,
}

/// `tile` is a multiple of four.
pub fn shader(format: Format, tile: usize) -> String {
    let mats = tile / 4;
    // Where the two halves of each decoded group of eight weights meet the inputs, in vec4s from the block's start.
    let (decode, low, high) = match format {
        Format::Q4 => (
            "let word = words[k];
            let bytes = vec4<u32>(word, word >> 8u, word >> 16u, word >> 24u);
            let wl = vec4<f32>(bytes & vec4<u32>(15u)) - 8.0;
            let wh = vec4<f32>((bytes >> vec4<u32>(4u)) & vec4<u32>(15u)) - 8.0;",
            "k",
            "4u + k",
        ),
        Format::F16 => (
            "let pairs = weights[(row * blocks + b) * 4u + k];
            let wl = vec4<f32>(unpack2x16float(pairs.x), unpack2x16float(pairs.y));
            let wh = vec4<f32>(unpack2x16float(pairs.z), unpack2x16float(pairs.w));",
            "2u * k",
            "2u * k + 1u",
        ),
    };
    // Four inputs as the columns of a matrix, so that `w * inputs` is their four partial dot products.
    let inputs = |m: usize, at: &str| {
        let columns: Vec<String> =
            (m * 4..m * 4 + 4).map(|c| format!("x[min(col + {c}u, p.n - 1u) * stride + b * 8u + {at}]")).collect();
        format!("mat4x4<f32>({})", columns.join(", "))
    };
    let products: String = (0..mats)
        .map(|m| format!("acc[{m}] += wl * {} + wh * {};\n            ", inputs(m, low), inputs(m, high)))
        .collect();
    // The four words of a Q4 block are read at once: one read of 16 bytes instead of four of 4.
    let load = match format {
        Format::Q4 => "let words = weights[row * blocks + b];",
        Format::F16 => "",
    };
    let (scale, scales) = match format {
        Format::Q4 => (
            "let s = row * blocks + b;
        let scale = unpack2x16float(scales[s >> 1u])[s & 1u];",
            "@group(0) @binding(4) var<storage, read> scales: array<u32>;",
        ),
        Format::F16 => ("let scale = 1.0;", ""),
    };
    format!(
        r#"
struct Product {{ rows: u32, blocks: u32, n: u32, base: u32, parts: u32 }}
@group(0) @binding(0) var<storage, read> weights: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Product;
{scales}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let part = group.x % p.parts;
    let row = group.x / p.parts * 64u + lane;
    if (row >= p.rows) {{ return; }}
    let col = group.y * {tile}u;
    let blocks = p.blocks;
    let stride = blocks * 8u;
    var total: array<vec4<f32>, {mats}>;
    for (var b = part * blocks / p.parts; b < (part + 1u) * blocks / p.parts; b++) {{
        var acc: array<vec4<f32>, {mats}>;
        {load}
        for (var k = 0u; k < 4u; k++) {{
            {decode}
            {products}
        }}
        {scale}
        for (var m = 0u; m < {mats}u; m++) {{ total[m] += acc[m] * scale; }}
    }}
    for (var c = 0u; c < {tile}u; c++) {{
        if (col + c < p.n) {{ y[(p.base + part * p.n + col + c) * p.rows + row] = total[c / 4u][c % 4u]; }}
    }}
}}
"#
    )
}
