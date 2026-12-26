#define ROOT "CBV(b0), SRV(t0), SRV(t1), SRV(t2), UAV(u0), UAV(u1)"
#define PASSES 16
#define LEVELS 8
#define MATRICES 40
#define PARTS 8
#define TO_TRUNK 0x8000u
#define NO_ADDEND 0xffffu

struct Matrix {
    uint weights;
    uint inputs;
    uint outputs;
    uint by_row;
    uint source;
    uint target;
    uint addend;
    uint first;
};

struct Part {
    uint skip_weights;
    uint skip_inputs;
    uint skip_source;
    uint width;
    uint expand_weights;
    uint expand_inputs;
    uint expand_source;
    uint first;
};

cbuffer Shape : register(b0) {
    uint passes;
    uint levels;
    uint outputs;
    uint part_width;
    uint operations_at;
    uint scatter_at;
    uint2 unused;
    uint4 pass_ranges[PASSES];
    uint4 level_ranges[LEVELS];
    Matrix matrices[MATRICES];
    Part parts[PARTS];
};

ByteAddressBuffer plan : register(t0);
ByteAddressBuffer weights : register(t1);
ByteAddressBuffer features : register(t2);
RWByteAddressBuffer trunk : register(u0);
RWByteAddressBuffer result : register(u1);

half add(half a, half b) {
    precise float sum = (float)a + (float)b;
    return (half)sum;
}

half positive_zero(half value) {
    uint16_t bits = asuint16(value);
    return bits == (uint16_t)0x8000 ? (half)0 : value;
}

half fused(half a, half b, half c) {
    precise float scaled = (float)a * (float)b;
    precise float sum = scaled + (float)c;
    precise float taken = sum - scaled;
    precise float lost = (scaled - (sum - taken)) + ((float)c - taken);
    uint bits = asuint(sum);
    if (abs(lost) > 0 && (bits & 1) == 0)
        bits += (lost > 0) == (sum > 0) ? 1 : 0xffffffff;
    return (half)asfloat(bits);
}

half multiplied(half a, half b) {
    precise float scaled = (float)a * (float)b;
    return (half)scaled;
}

half quad(half4 v, half4 m) {
    return add(fused(v.x, m.x, multiplied(v.y, m.y)), fused(v.z, m.z, multiplied(v.w, m.w)));
}

half4 matrix_row(uint base, uint inputs, uint output, uint at) {
    return weights.Load<half4>(base + (output * inputs + at) * 2);
}

half4 matrix_column(uint base, uint inputs, uint width, uint output, uint at) {
    half4 m;
    [unroll] for (uint i = 0; i < 4; i++)
        m[i] = at + i < inputs ? weights.Load<half>(base + ((at + i) * width + output) * 2) : (half)0;
    return m;
}

#ifdef TRUNK

groupshared uint16_t cells[CELLS];

half cell(uint at) {
    return asfloat16(cells[at]);
}

half4 vector_at(uint source, uint inputs, uint at) {
    half4 v;
    [unroll] for (uint i = 0; i < 4; i++)
        v[i] = at + i < inputs ? cell(source + at + i) : (half)0;
    return v;
}

half product(Matrix m, uint output, uint q) {
    uint at = q * 4;
    half4 v = vector_at(m.source, m.inputs, at);
    half4 w = m.by_row != 0 ? matrix_row(m.weights, m.inputs, output, at) : matrix_column(m.weights, m.inputs, m.outputs, output, at);
    return quad(v, w);
}

half product_or_zero(Matrix m, uint output, uint q, uint quads) {
    return q < quads ? product(m, output, q) : (half)0;
}

struct Carry {
    half one;
    half two;
    half four;
    half all;
};

void carry(inout Carry held, uint at, half value) {
    if ((at & 1) == 0) {
        held.one = value;
        return;
    }
    value = add(held.one, value);
    if ((at & 2) == 0) {
        held.two = value;
        return;
    }
    value = add(held.two, value);
    if ((at & 4) == 0) {
        held.four = value;
        return;
    }
    held.all = add(held.four, value);
}

half far_column(Matrix m, uint output, uint quads, uint c) {
    half near = product_or_zero(m, output, c, quads);
    [loop] for (uint above = 32; above != 0; above -= 16) {
        if (c + above < quads)
            near = add(near, product(m, output, c + above));
    }
    if (c + 8 >= quads)
        return near;
    half far = product(m, output, c + 8);
    if (c + 24 < quads)
        far = add(far, product(m, output, c + 24));
    return add(near, far);
}

half far_pairs(Matrix m, uint output, uint quads) {
    Carry held = (Carry)0;
    [loop] for (uint i = 0; i < 8; i++)
        carry(held, i, far_column(m, output, quads, reversebits(i) >> 29));
    return held.all;
}

half near_pairs(Matrix m, uint output, uint quads) {
    half block[4] = { (half)0, (half)0, (half)0, (half)0 };
    [loop] for (uint b = 0; b * 8 < quads; b++) {
        Carry held = (Carry)0;
        [loop] for (uint i = 0; i < 8; i++)
            carry(held, i, product_or_zero(m, output, b * 8 + i, quads));
        block[b & 3] = held.all;
    }
    return add(add(block[0], block[1]), add(block[2], block[3]));
}

half larger(half a, half b) {
    return a == b ? asfloat16((uint16_t)(asuint16(a) & asuint16(b))) : (half)max((float)a, (float)b);
}

half smaller(half a, half b) {
    return a == b ? asfloat16((uint16_t)(asuint16(a) | asuint16(b))) : (half)min((float)a, (float)b);
}

half sine_of_turns(half value) {
    const float scale = f16tof32(12568);
    precise float x = (float)value;
    precise float turns = scale * x;
    precise float whole = (float)(half)trunc((float)(half)turns);
    precise float fraction = (float)(half)mad(x, scale, -whole);
    precise float centred = fraction == 0.0 ? fraction : fraction - round(fraction);
    precise float angle = centred * asfloat(0x40c90fdbu);
    return abs(centred) == 0.5 ? (half)0 : (half)sin(angle);
}

half evaluate(uint operation, half a, half b) {
    precise float value = 0;
    switch (operation) {
        case 3: value = (float)a + (float)b; break;
        case 4: value = (float)a - (float)b; break;
        case 5: value = (float)b * (float)a; break;
        case 6: value = (float)a * (float)(half)(1.0 / (float)b); break;
        case 8: return asfloat16((uint16_t)(asuint16(a) ^ (uint16_t)0x8000));
        case 9: return smaller(a, b);
        case 10: return larger(a, b);
        case 11: return sine_of_turns(a);
    }
    return (half)value;
}

void operate(uint at) {
    uint2 packed = plan.Load2(operations_at + at * 8);
    uint operation = packed.x & 0xffff;
    uint target = packed.x >> 16;
    uint a = packed.y & 0xffff;
    uint b = packed.y >> 16;
    uint16_t value;
    if (operation == 0)
        value = features.Load<uint16_t>(a * 2);
    else if (operation == 1)
        value = (uint16_t)a;
    else if (operation == 2)
        value = asuint16(smaller(larger(cell(a), (half)0), (half)1));
    else
        value = asuint16(evaluate(operation, cell(a), cell(b)));
    if (operation == 2)
        trunk.Store<uint16_t>(b * 2, value);
    cells[target] = value;
}

void multiply(uint output, uint first, uint count) {
    uint which = first;
    [loop] for (uint i = first + 1; i < first + count; i++)
        which = output >= matrices[i].first ? i : which;
    Matrix m = matrices[which];
    uint local = output - m.first;
    uint quads = (m.inputs + 3) / 4;
    half value = positive_zero(m.by_row != 0 ? near_pairs(m, local, quads) : far_pairs(m, local, quads));
    if (m.addend != NO_ADDEND)
        value = add(value, cell(m.addend + local));
    if (m.target >= TO_TRUNK)
        trunk.Store<half>((m.target - TO_TRUNK + local) * 2, value);
    else
        cells[m.target + local] = asuint16(value);
}

[RootSignature(ROOT)]
[numthreads(256, 1, 1)]
void trunk_main(uint thread : SV_GroupIndex) {
    [loop] for (uint p = 0; p < passes; p++) {
        [loop] for (uint i = thread; i < pass_ranges[p].y; i += 256)
            operate(pass_ranges[p].x + i);
        GroupMemoryBarrierWithGroupSync();
    }
    [loop] for (uint l = 0; l < levels; l++) {
        [loop] for (uint i = thread; i < level_ranges[l].z; i += 256)
            multiply(i, level_ranges[l].x, level_ranges[l].y);
        GroupMemoryBarrierWithGroupSync();
    }
}

#else

half4 vector_at(uint source, uint inputs, uint at) {
    half4 v = trunk.Load<half4>((source + at) * 2);
    return select(at + uint4(0, 1, 2, 3) < inputs, v, (half4)0);
}

half skip_product(Part part, uint output, uint q) {
    uint at = q * 4;
    return at < part.skip_inputs
        ? quad(vector_at(part.skip_source, part.skip_inputs, at), matrix_column(part.skip_weights, part.skip_inputs, part.width, output, at))
        : (half)0;
}

half expand_product(Part part, uint output, uint q) {
    uint at = q * 4;
    return at < part.expand_inputs
        ? quad(vector_at(part.expand_source, part.expand_inputs, at), matrix_row(part.expand_weights, part.expand_inputs, output, at))
        : (half)0;
}

half skip(Part part, uint output) {
    half t[8];
    [unroll] for (uint c = 0; c < 8; c++)
        t[c] = add(skip_product(part, output, c), skip_product(part, output, c + 8));
    return positive_zero(add(add(add(t[0], t[4]), add(t[2], t[6])), add(add(t[1], t[5]), add(t[3], t[7]))));
}

half expand(Part part, uint output) {
    half block[4];
    [unroll] for (uint b = 0; b < 4; b++) {
        block[b] = 0;
        [branch] if (b * 32 < part.expand_inputs) {
            half t[4];
            [unroll] for (uint p = 0; p < 4; p++)
                t[p] = add(expand_product(part, output, b * 8 + p * 2), expand_product(part, output, b * 8 + p * 2 + 1));
            block[b] = add(add(t[0], t[1]), add(t[2], t[3]));
        }
    }
    return positive_zero(add(add(block[0], block[1]), add(block[2], block[3])));
}

[RootSignature(ROOT)]
[numthreads(64, 1, 1)]
void wide_main(uint at : SV_DispatchThreadID) {
    if (at >= outputs)
        return;
    Part part = parts[min(at / part_width, PARTS - 1)];
    uint local = at - part.first;
    half value = add(expand(part, local), skip(part, local));
    uint target = plan.Load<uint16_t>(scatter_at + at * 2);
    result.Store<half>(target * 2, value);
}

#endif
