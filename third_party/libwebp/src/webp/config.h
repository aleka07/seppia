#ifndef SEPPIA_WEBP_CONFIG_H_
#define SEPPIA_WEBP_CONFIG_H_

// Minimal decoder-only config for vendored libwebp 1.6.0.
// x86-64 builds enable SSE2/SSE4.1/AVX2 (matching vendored *_sse2/_sse41/_avx2.c sources);
// ARM64 builds intentionally omit WEBP_HAVE_NEON so portable C fallbacks link cleanly on Apple Silicon.
#if defined(__x86_64__) || defined(_M_X64)
#define WEBP_HAVE_SSE2 1
#define WEBP_HAVE_SSE41 1
#define WEBP_HAVE_AVX2 1
#endif

#endif  // SEPPIA_WEBP_CONFIG_H_
