#include "core/host/checkpoint.h"
#include "core/host/convert.h"
#include "core/host/gguf.h"
#include "core/host/math.h"
#include "test_support.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;

struct ByteWriter {
    std::vector<std::byte> buf;

    template <class T>
    void pod(T v) {
        const std::size_t off = buf.size();
        buf.resize(off + sizeof(T));
        std::memcpy(buf.data() + off, &v, sizeof(T));
    }

    void raw(const void* p, std::size_t n) {
        const std::size_t off = buf.size();
        buf.resize(off + n);
        if (n > 0) std::memcpy(buf.data() + off, p, n);
    }

    void str(std::string_view s) {
        pod<uint64_t>(s.size());
        raw(s.data(), s.size());
    }

    void pad_to(std::size_t alignment) {
        const std::size_t target = math::align_up(buf.size(), alignment);
        buf.resize(target, std::byte{0});
    }

    void write_to(const std::filesystem::path& path) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(buf.data()),
                  static_cast<std::streamsize>(buf.size()));
    }
};

void write_kv_header(ByteWriter& w, std::string_view key, gguf::ValueType type) {
    w.str(key);
    w.pod<uint32_t>(static_cast<uint32_t>(type));
}

void test_all_13_kv_types_and_nvfp4_and_alignment() {
    test::TempDir tmp("seppia_gguf_full");
    const auto path = tmp.child("synthetic.gguf");

    ByteWriter w;
    w.raw("GGUF", 4);
    w.pod<uint32_t>(3);   // version v3
    w.pod<uint64_t>(4);   // 4 tensors
    w.pod<uint64_t>(14);  // 13 KV types + general.alignment

    write_kv_header(w, "general.alignment", gguf::ValueType::uint32);
    w.pod<uint32_t>(64);

    write_kv_header(w, "k.u8", gguf::ValueType::uint8);
    w.pod<uint8_t>(200);

    write_kv_header(w, "k.i8", gguf::ValueType::int8);
    w.pod<int8_t>(-42);

    write_kv_header(w, "k.u16", gguf::ValueType::uint16);
    w.pod<uint16_t>(60000);

    write_kv_header(w, "k.i16", gguf::ValueType::int16);
    w.pod<int16_t>(-12345);

    write_kv_header(w, "k.u32", gguf::ValueType::uint32);
    w.pod<uint32_t>(3000000000u);

    write_kv_header(w, "k.i32", gguf::ValueType::int32);
    w.pod<int32_t>(-999999);

    write_kv_header(w, "k.f32", gguf::ValueType::float32);
    w.pod<float>(3.5f);

    write_kv_header(w, "k.bool", gguf::ValueType::bool_);
    w.pod<uint8_t>(1);

    write_kv_header(w, "k.str", gguf::ValueType::string);
    w.str("generic_arch");

    write_kv_header(w, "k.arr_str", gguf::ValueType::array);
    w.pod<uint32_t>(static_cast<uint32_t>(gguf::ValueType::string));
    w.pod<uint64_t>(2);
    w.str("tok_a");
    w.str("tok_b");

    write_kv_header(w, "k.u64", gguf::ValueType::uint64);
    w.pod<uint64_t>(9000000000000ULL);

    write_kv_header(w, "k.i64", gguf::ValueType::int64);
    w.pod<int64_t>(-9000000000000LL);

    write_kv_header(w, "k.f64", gguf::ValueType::float64);
    w.pod<double>(2.718281828);

    // Tensor 0: f32 [4] -> 16 B at rel_offset 0
    w.str("t.f32");
    w.pod<uint32_t>(1);
    w.pod<uint64_t>(4);
    w.pod<uint32_t>(0);  // GGML_TYPE_F32
    w.pod<uint64_t>(0);

    // Tensor 1: bf16 [4, 2] -> 16 B at rel_offset 64
    w.str("t.bf16");
    w.pod<uint32_t>(2);
    w.pod<uint64_t>(4);
    w.pod<uint64_t>(2);
    w.pod<uint32_t>(30);  // GGML_TYPE_BF16
    w.pod<uint64_t>(64);

    // Tensor 2: nvfp4_ggml (type 40) [64, 3] -> 3 * 36 = 108 B at rel_offset 128
    w.str("t.nvfp4");
    w.pod<uint32_t>(2);
    w.pod<uint64_t>(64);
    w.pod<uint64_t>(3);
    w.pod<uint32_t>(40);  // GGML_TYPE_NVFP4
    w.pod<uint64_t>(128);

    // Tensor 3: q4_k (type 12) [256, 2] -> 2 * 144 = 288 B at rel_offset 256
    w.str("t.q4k");
    w.pod<uint32_t>(2);
    w.pod<uint64_t>(256);
    w.pod<uint64_t>(2);
    w.pod<uint32_t>(12);  // GGML_TYPE_Q4_K
    w.pod<uint64_t>(256);

    w.pad_to(64);
    const std::size_t data_start = w.buf.size();

    const float f32_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    w.raw(f32_data, sizeof(f32_data));
    w.buf.resize(data_start + 64, std::byte{0});

    uint16_t bf16_data[8];
    for (int i = 0; i < 8; ++i) bf16_data[i] = f32_to_bf16(static_cast<float>(i) - 3.0f);
    w.raw(bf16_data, sizeof(bf16_data));
    w.buf.resize(data_start + 128, std::byte{0});

    std::vector<uint8_t> nvfp4_data(3 * 36, 0x5Au);
    w.raw(nvfp4_data.data(), nvfp4_data.size());
    w.buf.resize(data_start + 256, std::byte{0});

    std::vector<uint8_t> q4k_data(2 * 144, 0x3Cu);
    w.raw(q4k_data.data(), q4k_data.size());

    w.write_to(path);

    gguf::File gf(path);
    SEPPIA_TEST_EQ(gf.version(), uint32_t{3});
    SEPPIA_TEST_EQ(gf.alignment(), std::size_t{64});
    SEPPIA_TEST_EQ(gf.data_offset(), static_cast<uint64_t>(data_start));

    SEPPIA_TEST_EQ(gf.kv_u64("k.u8").value(), uint64_t{200});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i8").value(), int64_t{-42});
    SEPPIA_TEST_EQ(gf.kv_u64("k.u16").value(), uint64_t{60000});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i16").value(), int64_t{-12345});
    SEPPIA_TEST_EQ(gf.kv_u64("k.u32").value(), uint64_t{3000000000u});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i32").value(), int64_t{-999999});
    SEPPIA_TEST_NEAR(gf.kv_f64("k.f32").value(), 3.5, 1e-6);
    SEPPIA_TEST_EQ(gf.kv_bool("k.bool").value(), true);
    SEPPIA_TEST_EQ(gf.kv_string("k.str").value(), std::string_view("generic_arch"));
    const auto* arr = gf.kv_string_array("k.arr_str");
    SEPPIA_TEST_CHECK(arr != nullptr && arr->size() == 2 && (*arr)[0] == "tok_a" && (*arr)[1] == "tok_b");
    SEPPIA_TEST_EQ(gf.kv_u64("k.u64").value(), uint64_t{9000000000000ULL});
    SEPPIA_TEST_EQ(gf.kv_i64("k.i64").value(), int64_t{-9000000000000LL});
    SEPPIA_TEST_NEAR(gf.kv_f64("k.f64").value(), 2.718281828, 1e-9);

    const gguf::TensorInfo& t_nvfp4 = gf.require("t.nvfp4");
    SEPPIA_TEST_EQ(static_cast<int>(t_nvfp4.storage), static_cast<int>(weights::Storage::nvfp4_ggml));
    SEPPIA_TEST_EQ(t_nvfp4.bytes, std::size_t{108});
    SEPPIA_TEST_EQ(static_cast<uint8_t>(t_nvfp4.data[0]), uint8_t{0x5Au});

    const gguf::TensorInfo& t_q4k = gf.require("t.q4k");
    SEPPIA_TEST_EQ(static_cast<int>(t_q4k.storage), static_cast<int>(weights::Storage::q4_k));
    SEPPIA_TEST_EQ(t_q4k.bytes, std::size_t{288});

    const auto f32_out = gf.read_f32("t.f32");
    SEPPIA_TEST_EQ(f32_out.size(), std::size_t{4});
    SEPPIA_TEST_EQ(f32_out[3], 4.0f);

    const auto bf16_out = gf.read_f32("t.bf16");
    SEPPIA_TEST_EQ(bf16_out.size(), std::size_t{8});
    SEPPIA_TEST_NEAR(bf16_out[0], -3.0f, 1e-6);
    SEPPIA_TEST_NEAR(bf16_out[7], 4.0f, 1e-6);

    checkpoint::Bundle ckpt(path);
    SEPPIA_TEST_EQ(static_cast<int>(ckpt.container()), static_cast<int>(weights::Container::gguf));
    SEPPIA_TEST_CHECK(ckpt.gguf() != nullptr);
    SEPPIA_TEST_CHECK(ckpt.safetensors() == nullptr);
    SEPPIA_TEST_EQ(ckpt.size(), std::size_t{4});
    SEPPIA_TEST_EQ(ckpt.require("t.nvfp4").bytes, std::size_t{108});
    SEPPIA_TEST_EQ(ckpt.read_f32("t.f32")[2], 3.0f);
}

void test_default_alignment_and_rejections() {
    test::TempDir tmp("seppia_gguf_err");

    // Bad version (v2 rejected).
    {
        ByteWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(2);
        w.pod<uint64_t>(0);
        w.pod<uint64_t>(0);
        const auto p = tmp.child("v2.gguf");
        w.write_to(p);
        SEPPIA_TEST_THROWS(gguf::File{p}, std::runtime_error);
    }

    // Row-divisibility violation: Q4_K needs ne0 % 256 == 0, supply ne0 = 128.
    {
        ByteWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(1);
        w.pod<uint64_t>(0);
        w.str("bad_q4k");
        w.pod<uint32_t>(2);
        w.pod<uint64_t>(128);
        w.pod<uint64_t>(2);
        w.pod<uint32_t>(12);  // Q4_K
        w.pod<uint64_t>(0);
        w.pad_to(32);
        w.buf.resize(w.buf.size() + 512, std::byte{0});
        const auto p = tmp.child("bad_row.gguf");
        w.write_to(p);
        SEPPIA_TEST_THROWS(gguf::File{p}, std::runtime_error);
    }

    // Truncated tensor payload rejected.
    {
        ByteWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(1);
        w.pod<uint64_t>(0);
        w.str("trunc_nvfp4");
        w.pod<uint32_t>(1);
        w.pod<uint64_t>(64);
        w.pod<uint32_t>(40);  // nvfp4_ggml needs 36 bytes
        w.pod<uint64_t>(0);
        w.pad_to(32);
        w.buf.resize(w.buf.size() + 20, std::byte{0});
        const auto p = tmp.child("trunc.gguf");
        w.write_to(p);
        SEPPIA_TEST_THROWS(gguf::File{p}, std::runtime_error);
    }

    // Default alignment 32 with zero KV entries.
    {
        ByteWriter w;
        w.raw("GGUF", 4);
        w.pod<uint32_t>(3);
        w.pod<uint64_t>(0);
        w.pod<uint64_t>(0);
        w.pad_to(32);
        const auto p = tmp.child("empty_default_align.gguf");
        w.write_to(p);
        gguf::File gf(p);
        SEPPIA_TEST_EQ(gf.alignment(), std::size_t{32});
        SEPPIA_TEST_EQ(gf.data_offset(), uint64_t{32});
    }
}

}  // namespace

int main() {
    return seppia::test::run("core_gguf", [] {
        test_all_13_kv_types_and_nvfp4_and_alignment();
        test_default_alignment_and_rejections();
    });
}
