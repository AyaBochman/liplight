#!/usr/bin/env python3
"""Build weight-free ONNX graphs for Liplight's Russian and French reader.

Usage from the repository root:
  python3 -m pip install numpy onnx==1.17.0
  python3 tools/export_multivsr.py /path/to/weights

Supply the pinned visual-runtime.pth and model-runtime.pth files locally.
No downloads or PyTorch deserialization. Only the numeric ZIP storage
entries are indexed. Checksums bind their ordering to this exact revision.

Architecture: Prajwal et al., Scaling Multilingual Visual Speech Recognition.
https://github.com/Sindhu-Hegde/multivsr
https://www.robots.ox.ac.uk/~vgg/research/multivsr/
"""

import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import struct
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

SOURCE = "https://huggingface.co/dkmdkdkdk/dauys-multivsr-runtime/resolve/a48cc78ce8089ddd6b948c39eae4100dc6ac6bba/"
CHECKPOINTS = {
    "visual": (51884921, "25d60066da45ca1068612c84db10cd08ff2a8410f64d28925049fcd1b12a5710"),
    "model": (1145284118, "af0773d50d781cc4fbd739f3ea27f6a9752567bde5bb5691bba54e33dcea62e0"),
}
CHUNK_BYTES = 8 * 1024 * 1024


def linear_shapes(key, rows, cols, bias=True):
    yield key + ".weight", (rows, cols)
    if bias:
        yield key + ".bias", (rows,)


def visual_shapes():
    # Upstream stores each convolution, its normalization and a batch counter.
    for i, shape in enumerate(((64, 3, 5, 5, 5), (128, 64, 1, 3, 3), (128, 128, 1, 3, 3))):
        base = f"feat_extrator.encoder.{i}.conv_block"
        yield base + ".0.weight", shape
        yield base + ".0.bias", (shape[0],)
        for key in ("weight", "bias", "running_mean", "running_var"):
            yield base + ".1." + key, (shape[0],)
        yield None, ()
    yield "hwposition.row_embed.weight", (64, 64)
    yield "hwposition.col_embed.weight", (64, 64)
    yield from linear_shapes("pooler", 1, 512)
    for block, d in enumerate((256, 512)):
        for layer in range(3):
            prefix = f"encoder.transformer_blocks.{block}.layers.layers.{layer}."
            for head in ("q", "k", "v", "out"):
                yield from linear_shapes(prefix + "0.fn.to_" + head, d, d, head == "out")
            yield prefix + "0.norm.weight", (d,)
            yield prefix + "0.norm.bias", (d,)
            yield from linear_shapes(prefix + "1.fn.fn.w1", 4 * d, d)
            yield from linear_shapes(prefix + "1.fn.fn.w2", d, 4 * d)
            yield prefix + "1.norm.weight", (d,)
            yield prefix + "1.norm.bias", (d,)
    for block, src, d in ((0, 128, 256), (1, 1024, 512)):
        prefix = f"encoder.patch_projectors.{block}.1."
        yield from linear_shapes(prefix + "fc1", d, src)
        yield from linear_shapes(prefix + "fc2", d, d)


def model_shapes():
    for stage in ("encoder", "decoder"):
        attention = ("self_attn",) if stage == "encoder" else ("self_attn", "src_attn")
        for layer in range(12):
            base = f"{stage}.layers.{layer}."
            for kind in attention:
                for i in range(4):
                    yield from linear_shapes(f"{base}{kind}.linears.{i}", 768, 768)
            yield from linear_shapes(base + "feed_forward.w_1", 3072, 768)
            yield from linear_shapes(base + "feed_forward.w_2", 768, 3072)
            for i in range(len(attention) + 1):
                for key in ("a_2", "b_2"):
                    yield f"{base}sublayer.{i}.norm.{key}", (768,)
        for key in ("a_2", "b_2"):
            yield f"{stage}.norm.{key}", (768,)
    yield from linear_shapes("src_embed.0", 768, 512)
    yield "src_embed.1.pe", (1, 5000, 768)
    yield "tgt_embed.0.lut.weight", (51865, 768)
    yield "tgt_embed.1.pe", (1, 5000, 768)
    yield from linear_shapes("generator.proj", 51865, 768)


def index_checkpoint(folder, tag, shapes):
    size, digest = CHECKPOINTS[tag]
    path = folder / f"{tag}-runtime.pth"
    if path.stat().st_size != size:
        raise ValueError(f"{path} has the wrong size. Expected {size} bytes.")
    chunks = []
    total = hashlib.sha256()
    index = {}
    with path.open("rb") as src:
        while block := src.read(CHUNK_BYTES):
            chunks.append(hashlib.sha256(block).hexdigest())
            total.update(block)
        if total.hexdigest() != digest:
            raise ValueError(f"{path} failed SHA-256 verification")
        with ZipFile(src) as archive:
            for tensor_id, (key, shape) in enumerate(shapes):
                if key is None:
                    continue
                member = archive.getinfo(f"{path.stem}/data/{tensor_id}")
                src.seek(member.header_offset + 26)
                name_bytes, extra_bytes = struct.unpack("<HH", src.read(4))
                offset = src.tell() + name_bytes + extra_bytes
                length = member.file_size
                if (
                    member.compress_type != ZIP_STORED
                    or length != prod(shape) * 4
                    or offset % 64
                    or offset + length > size
                ):
                    raise ValueError(f"Unexpected tensor layout in {path} for {key}")
                index[key] = (shape, offset, length)
    return index, dict(url=SOURCE + path.name, bytes=size, sha256=digest, chunks=chunks)


def value(name, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


class Graph:
    """ONNX builder. External tensors are concatenated in graph order, independent of ZIP order."""

    def __init__(self, name, index):
        self.name = name
        self.index = index
        self.nodes = []
        self.params = {}
        self.ranges = []
        self.constants = {}
        self.size = 0

    def w(self, name, rows=None):
        if name in self.params:
            return name
        shape, offset, size = self.index[name]
        if rows is not None:
            if shape[:2] != (1, 5000) or rows > 5000:
                raise ValueError("Invalid positional encoding")
            size = size // 5000 * rows
            shape = (rows, 768)
        tensor = T(name=name, data_type=T.FLOAT, dims=shape, data_location=T.EXTERNAL)
        for key, v in [("location", "weights"), ("offset", self.size), ("length", size)]:
            tensor.external_data.add(key=key, value=str(v))
        self.params[name] = tensor
        self.ranges.append([offset, size])
        self.size += size
        return name

    def literal(self, val):
        if isinstance(val, str):
            return val
        data = np.asarray(val, dtype=np.float32 if isinstance(val, float) else np.int64)
        key = (data.dtype, data.shape, data.tobytes())
        if key not in self.constants:
            name = f"c{len(self.constants)}"
            self.params[name] = nh.from_array(data, name)
            self.constants[key] = name
        return self.constants[key]

    def op(self, kind, *args, out=None, **attrs):
        dest = out or f"x{len(self.nodes)}"
        self.nodes.append(
            h.make_node(kind, [self.literal(a) for a in args], [dest], name=dest, **attrs)
        )
        return dest

    def linear(self, x, prefix):
        args = [x, self.w(prefix + ".weight")]
        if prefix + ".bias" in self.index:
            args.append(self.w(prefix + ".bias"))
        return self.op("Gemm", *args, transB=1)

    def norm(self, x, prefix):
        # Original transformer uses the *sample* standard deviation, epsilon outside sqrt.
        o = self.op
        centered = o("Sub", x, o("ReduceMean", x, axes=[-1]))
        square_mean = o("ReduceMean", o("Mul", centered, centered), axes=[-1])
        std = o("Sqrt", o("Mul", square_mean, 768 / 767))
        return o(
            "Add",
            o("Div", o("Mul", centered, self.w(prefix + ".a_2")), o("Add", std, 1e-6)),
            self.w(prefix + ".b_2"),
        )

    def ff(self, x, prefix, idx):
        y = self.norm(x, prefix + f".sublayer.{idx}.norm")
        y = self.op("Relu", self.linear(y, prefix + ".feed_forward.w_1"))
        return self.op("Add", x, self.linear(y, prefix + ".feed_forward.w_2"))

    def heads(self, x, batched=False):
        if batched:
            return self.op("Reshape", x, [-1, 12, 1, 64])
        return self.op("Transpose", self.op("Reshape", x, [-1, 12, 64]), perm=[1, 0, 2])

    def attention(self, q, k, v, prefix, batched=False):
        o = self.op
        transposed = o("Transpose", k, perm=[0, 1, 3, 2] if batched else [0, 2, 1])
        probs = o("Softmax", o("Mul", o("MatMul", q, transposed), 0.125), axis=-1)
        context = o("MatMul", probs, v)
        if not batched:
            context = o("Transpose", context, perm=[1, 0, 2])
        return self.linear(o("Reshape", context, [-1, 768]), prefix + ".3")

    def build(self, inputs, outputs):
        graph = h.make_graph(self.nodes, self.name, inputs, outputs, list(self.params.values()))
        model = h.make_model(
            graph, producer_name="Liplight", ir_version=9, opset_imports=[h.make_opsetid("", 17)]
        )
        return model.SerializeToString(), dict(size=self.size, ranges=self.ranges)


def encode(index):
    """Turn up to 350 frame embeddings into reusable cross-attention keys and values."""
    g = Graph("encode", index)
    o, w = g.op, g.w
    n = o("Shape", "feats", end=1)
    pos = o("Slice", w("src_embed.1.pe", 350), [0], n, [0])
    x = o("Add", g.linear("feats", "src_embed.0"), pos)
    for i in range(12):
        p = f"encoder.layers.{i}"
        y = g.norm(x, p + ".sublayer.0.norm")
        a = p + ".self_attn.linears"
        q, k, v = [g.heads(g.linear(y, a + f".{j}")) for j in range(3)]
        x = g.ff(o("Add", x, g.attention(q, k, v, a)), p, 1)
    x = g.norm(x, "encoder.norm")
    kv = []
    for i in range(12):
        for j in (1, 2):
            val = g.linear(x, f"decoder.layers.{i}.src_attn.linears.{j}")
            kv.append(o("Unsqueeze", g.heads(val), [0]))
    o("Concat", *kv, axis=0, out="cross")
    return g.build([value("feats", ["T", 512])], [value("cross", [24, 12, "T", 64])])


def decode(index):
    """One cached step for a batch of beams. Start with an empty past and use at most 256 tokens."""
    g = Graph("decode", index)
    o, w = g.op, g.w
    pos_index = o("Shape", "past", start=3, end=4)
    pos = o("Gather", w("tgt_embed.1.pe", 256), pos_index, axis=0)
    words = o("Gather", w("tgt_embed.0.lut.weight"), o("Squeeze", "token", [1]), axis=0)
    x = o("Add", o("Mul", words, 768**0.5), pos)
    acc = []
    for i in range(12):
        p = f"decoder.layers.{i}"
        y = g.norm(x, p + ".sublayer.0.norm")
        a = p + ".self_attn.linears"
        q = g.heads(g.linear(y, a + ".0"), True)
        kv = []
        for j in range(2):
            before = o("Gather", "past", 2 * i + j, axis=1)
            cur = g.heads(g.linear(y, a + f".{j + 1}"), True)
            kv.append(o("Concat", before, cur, axis=2))
            acc.append(o("Unsqueeze", kv[-1], [1]))
        x = o("Add", x, g.attention(q, *kv, a, True))
        y = g.norm(x, p + ".sublayer.1.norm")
        a = p + ".src_attn.linears"
        q = g.heads(g.linear(y, a + ".0"), True)
        k, v = [o("Gather", "cross", [2 * i + j], axis=0) for j in range(2)]
        x = g.ff(o("Add", x, g.attention(q, k, v, a, True)), p, 2)
    x = g.norm(x, "decoder.norm")
    o("Gemm", x, w("generator.proj.weight"), w("generator.proj.bias"), transB=1, out="logits")
    o("Concat", *acc, axis=1, out="present")
    return g.build(
        [
            value("token", ["B", 1], T.INT32),
            value("cross", [24, 12, "T", 64]),
            value("past", ["B", 24, 12, "P", 64]),
        ],
        [value("logits", ["B", 51865]), value("present", ["B", 24, 12, "N", 64])],
    )


def visual(index):
    """Turn RGB frames at 25 Hz into embeddings. Each output depends on two neighboring frames per side."""
    g = Graph("visual", index)
    o, w = g.op, g.w
    x = o("Unsqueeze", o("Transpose", "frames", perm=[3, 0, 1, 2]), [0])
    for i in range(3):
        prefix = f"feat_extrator.encoder.{i}.conv_block"
        pad = [2, 2, 2] if i == 0 else [0, 1, 1]
        stride = [1, 1, 1] if i == 2 else [1, 2, 2]
        y = o(
            "Conv", x, w(prefix + ".0.weight"), w(prefix + ".0.bias"), strides=stride, pads=pad * 2
        )
        y = o(
            "BatchNormalization",
            y,
            *[w(prefix + ".1." + s) for s in ("weight", "bias", "running_mean", "running_var")],
            epsilon=1e-5,
        )
        x = o("Relu", o("Add", x, y) if i == 2 else y)
    x = o("Transpose", o("Squeeze", x, [0]), perm=[1, 2, 3, 0])
    cols = o("Gather", w("hwposition.col_embed.weight"), list(range(24)) * 24, axis=0)
    rows = o("Gather", w("hwposition.row_embed.weight"), [i // 24 for i in range(576)], axis=0)
    x = o("Add", x, o("Reshape", o("Concat", cols, rows, axis=1), [24, 24, 128]))
    for block, dim in enumerate((256, 512)):
        seq = 576 if not block else 144
        d = dim // 8
        if block:
            x = o("Transpose", o("Reshape", x, [-1, 12, 2, 12, 2, 256]), perm=[0, 1, 3, 2, 4, 5])
        x = o("Reshape", x, [-1, 128 if not block else 1024])
        proj = f"encoder.patch_projectors.{block}.1."
        x = g.linear(o("Relu", g.linear(x, proj + "fc1")), proj + "fc2")
        for layer in range(3):
            prefix = f"encoder.transformer_blocks.{block}.layers.layers.{layer}."
            y = o(
                "LayerNormalization",
                x,
                w(prefix + "0.norm.weight"),
                w(prefix + "0.norm.bias"),
                epsilon=1e-5,
            )

            def head(label):
                val = g.linear(y, prefix + "0.fn.to_" + label)
                return o("Transpose", o("Reshape", val, [-1, seq, 8, d]), perm=[0, 2, 1, 3])

            q = o("Mul", o("Softmax", head("q"), axis=-1), d**-0.5)
            k = o("Softmax", o("Transpose", head("k"), perm=[0, 1, 3, 2]), axis=-1)
            y = o("MatMul", q, o("MatMul", k, head("v")))
            y = o("Reshape", o("Transpose", y, perm=[0, 2, 1, 3]), [-1, dim])
            x = o("Add", x, g.linear(y, prefix + "0.fn.to_out"))
            y = o(
                "LayerNormalization",
                x,
                w(prefix + "1.norm.weight"),
                w(prefix + "1.norm.bias"),
                epsilon=1e-5,
            )
            y = g.linear(y, prefix + "1.fn.fn.w1")
            y = o("Mul", o("Mul", y, 0.5), o("Add", 1.0, o("Erf", o("Mul", y, 2**-0.5))))
            x = o("Add", x, g.linear(y, prefix + "1.fn.fn.w2"))
    attn = o("Softmax", o("Reshape", g.linear(x, "pooler"), [-1, 1, 144]), axis=-1)
    o("Squeeze", o("MatMul", attn, o("Reshape", x, [-1, 144, 512])), [1], out="feats")
    return g.build([value("frames", ["T", 96, 96, 3])], [value("feats", ["T", 512])])


def main():
    parser = argparse.ArgumentParser(
        description="Generate the weight-free MultiVSR graphs and download manifest."
    )
    parser.add_argument(
        "weights", type=Path, help="Directory with the two original runtime .pth files"
    )
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "multi")
    args = parser.parse_args()
    images, visual_meta = index_checkpoint(args.weights, "visual", visual_shapes())
    language, model_meta = index_checkpoint(args.weights, "model", model_shapes())
    args.out.mkdir(exist_ok=True, parents=True)
    manifest = {}
    for builder, source, meta in [
        (visual, images, visual_meta),
        (encode, language, model_meta),
        (decode, language, model_meta),
    ]:
        graph, layout = builder(source)
        name = builder.__name__
        (args.out / f"{name}.graph").write_bytes(graph)
        manifest[name] = {**meta, **layout}
    (args.out / "index.json").write_text(
        json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
