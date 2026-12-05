struct Routed {
    n: u32,                       // experts of this layer and token that are in VRAM
    slot: array<vec4<u32>, 3>,    // where those are in the layer's buffer: expert j at slot[j / 4][j % 4]
    weight: array<vec4<f32>, 3>,  // their routing weights
}
override EXPERTS: u32;   // at most 512
override USED: u32;      // at most 12, what Routed holds
const NONE = 0xffffffffu;

struct Rule {
    stand: u32,  // what stands in for a wanted expert not held: 0 the best held one, 1 none and the others rescaled, 2 none
    wait: u32,   // of the wanted, how many of the heaviest count as held
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read> logits: array<f32>;            // [position][EXPERTS + 1]
@group(0) @binding(1) var<storage, read_write> picked: array<u32>;      // [position][USED experts best first, USED weights (f32 bits), USED wanted]
@group(0) @binding(2) var<storage, read> slots: array<u32>;             // [expert]: its slot in the layer's VRAM buffer, or NONE
@group(0) @binding(3) var<storage, read_write> routed: array<Routed>;   // [position]: the picks VRAM holds, their slots and weights
@group(0) @binding(4) var<storage, read> mask: array<u32>;              // bit e % 32 of word e / 32: VRAM or RAM holds expert e
@group(0) @binding(5) var<uniform> rule: Rule;

var<workgroup> logit: array<vec4<f32>, 128>;   // the logits, four at a time; a place past EXPERTS never ranks
var<workgroup> order: array<u32, 512>;         // [rank]: the expert, by its logit, of equal logits the lower number first
var<workgroup> marks: array<atomic<u32>, 16>;
var<workgroup> held: array<u32, 16>;

fn here(e: u32) -> u32 {
    return (held[e / 32u] >> (e % 32u)) & 1u;
}

fn logit_of(e: u32) -> f32 {
    return logit[e / 4u][e % 4u];
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.x;
    if (lane < 128u) {
        var four = vec4<f32>(-3.0e38);
        for (var c = 0u; c < 4u; c++) {
            if (4u * lane + c < EXPERTS) {
                four[c] = logits[at * (EXPERTS + 1u) + 4u * lane + c];
            }
        }
        logit[lane] = four;
    }
    if (lane < 16u) {
        atomicStore(&marks[lane], mask[lane]);
    }
    workgroupBarrier();
    // Each expert's rank among all: how many have a higher logit, or the same and a lower number.
    // A thread ranks two experts, 256 apart, in one walk over the logits.
    let mine = array<vec4<f32>, 2>(vec4<f32>(logit_of(lane)), vec4<f32>(logit_of(lane + 256u)));
    var rank = vec2<u32>(0u);
    for (var k = 0u; k < 128u; k++) {
        let four = logit[k];
        let number = vec4<u32>(4u * k, 4u * k + 1u, 4u * k + 2u, 4u * k + 3u);
        rank.x += dot(vec4<u32>((four > mine[0]) | ((four == mine[0]) & (number < vec4<u32>(lane)))), vec4<u32>(1u));
        rank.y += dot(vec4<u32>((four > mine[1]) | ((four == mine[1]) & (number < vec4<u32>(lane + 256u)))), vec4<u32>(1u));
    }
    if (lane < EXPERTS) {
        order[rank.x] = lane;
    }
    if (lane + 256u < EXPERTS) {
        order[rank.y] = lane + 256u;
    }
    workgroupBarrier();
    if (lane < min(rule.wait, USED)) {
        let e = order[lane];
        atomicOr(&marks[e / 32u], 1u << (e % 32u)); // waited for
    }
    workgroupBarrier();
    if (lane < 16u) {
        held[lane] = atomicLoad(&marks[lane]);
    }
    workgroupBarrier();
    if (lane == 0u) {
        // The best of the held, in the order of their ranks; should they be fewer than USED, then the best of the others.
        var best: array<u32, 32>; // the picks, and from 16 on their weights
        var found = 0u;
        for (var r = 0u; r < EXPERTS && found < USED; r++) {
            if (here(order[r]) == 1u) {
                best[found] = order[r];
                found++;
            }
        }
        for (var r = 0u; r < EXPERTS && found < USED; r++) {
            if (here(order[r]) == 0u) {
                best[found] = order[r];
                found++;
            }
        }
        let row = at * 3u * USED;
        var n = 0u; // the picks VRAM holds
        var k = 0u; // the picks
        if (rule.stand == 1u || rule.stand == 2u) {
            // The wanted that are held, the others left out.
            let top = logit_of(order[0]);
            var sum = 0.0;
            for (var j = 0u; j < USED; j++) {
                if (rule.stand == 2u || here(order[j]) == 1u) {
                    sum += exp(logit_of(order[j]) - top);
                }
            }
            for (var j = 0u; j < USED; j++) {
                let e = order[j];
                if (here(e) == 1u) {
                    best[k] = e;
                    best[16u + k] = bitcast<u32>(exp(logit_of(e) - top) / sum);
                    k++;
                }
            }
        } else {
            let top = logit_of(best[0]);
            var sum = 0.0;
            for (var j = 0u; j < USED; j++) {
                sum += exp(logit_of(best[j]) - top);
            }
            for (var j = 0u; j < USED; j++) {
                best[16u + j] = bitcast<u32>(exp(logit_of(best[j]) - top) / sum);
            }
            k = USED;
        }
        for (var j = 0u; j < USED; j++) {
            let e = select(NONE, best[j], j < k);
            let w = select(0.0, bitcast<f32>(best[16u + j]), j < k);
            picked[row + j] = e;
            picked[row + USED + j] = bitcast<u32>(w);
            picked[row + 2u * USED + j] = order[j];
            if (j < k && slots[e] != NONE) {
                routed[at].slot[n / 4u][n % 4u] = slots[e];
                routed[at].weight[n / 4u][n % 4u] = w;
                n++;
            }
        }
        routed[at].n = n;
    }
}
